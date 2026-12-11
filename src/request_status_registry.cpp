//*****************************************************************************
// Copyright 2026 Intel Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//*****************************************************************************
#include "request_status_registry.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include <rapidjson/stringbuffer.h>
#include <rapidjson/writer.h>

namespace ovms {

RequestStatusRegistry& RequestStatusRegistry::instance() {
    static RequestStatusRegistry registry;
    return registry;
}

int64_t RequestStatusRegistry::nowUs() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void RequestStatusRegistry::registerRequest(const std::string& id, const std::string& model) {
    std::lock_guard<std::mutex> lock(mtx);
    if (idIndex.count(id))
        return;  // defensive: ids are unique per request by construction
    evictOldTerminalLocked();
    uint64_t seq = ++seqCounter;
    Record record;
    record.snap.id = id;
    record.snap.model = model;
    record.snap.seqNo = seq;
    record.snap.submittedAtUs = nowUs();
    record.snap.status = RequestLifecycleStatus::QUEUED;
    records.emplace(seq, std::move(record));
    idIndex.emplace(id, seq);
}

void RequestStatusRegistry::markScheduled(const std::string& id) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return;
    auto& rec = records.at(it->second);
    if (rec.snap.scheduledAtUs == 0)
        rec.snap.scheduledAtUs = nowUs();
    // No pipeline probe attached: queue-less servable (legacy pipelines).
    // Generation starts immediately once scheduled, so promote to RUNNING.
    if (!rec.scheduledProbe && rec.snap.startedAtUs == 0 && rec.snap.completedAtUs == 0) {
        rec.snap.startedAtUs = nowUs();
        rec.snap.status = RequestLifecycleStatus::RUNNING;
    }
}

void RequestStatusRegistry::markStarted(const std::string& id) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return;
    auto& rec = records.at(it->second);
    if (rec.snap.startedAtUs == 0 && rec.snap.completedAtUs == 0) {
        rec.snap.startedAtUs = nowUs();
        rec.snap.status = RequestLifecycleStatus::RUNNING;
        rec.startedExact = true;
    }
}

void RequestStatusRegistry::markCompleted(const std::string& id, int64_t ttftUs) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return;
    auto& rec = records.at(it->second);
    if (rec.snap.completedAtUs != 0)
        return;  // already terminal
    // Exact start when genai reports TTFT: the metric measures from pipeline
    // submission to first token, so start = scheduled + ttft. Only applied to
    // inferred starts — an exactly observed start (streaming first chunk) wins.
    if (!rec.startedExact && ttftUs >= 0 && rec.snap.scheduledAtUs > 0) {
        rec.snap.startedAtUs = rec.snap.scheduledAtUs + ttftUs;
        rec.snap.ttftUs = ttftUs;
    } else if (ttftUs >= 0) {
        rec.snap.ttftUs = ttftUs;
    }
    if (rec.snap.startedAtUs == 0)
        rec.snap.startedAtUs = nowUs();
    rec.snap.completedAtUs = nowUs();
    rec.snap.status = RequestLifecycleStatus::COMPLETED;
}

void RequestStatusRegistry::markFailed(const std::string& id, const std::string& error) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return;
    auto& rec = records.at(it->second);
    if (rec.snap.completedAtUs != 0)
        return;  // already terminal
    rec.snap.completedAtUs = nowUs();
    rec.snap.status = RequestLifecycleStatus::FAILED;
    rec.snap.error = error;
}

void RequestStatusRegistry::attachScheduledProbe(const std::string& id, std::function<std::optional<size_t>()> probe) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return;
    auto& rec = records.at(it->second);
    rec.scheduledProbe = std::move(probe);
}

// Refines QUEUED -> RUNNING for unary in-flight requests using pipeline
// probes. Called with the registry lock held (query/list paths); genai's
// get_metrics() is a lightweight scheduler snapshot with no callback into
// this registry, so holding the lock across the probe is safe.
void RequestStatusRegistry::refineQueuedLocked() {
    for (auto& [seq, rec] : records) {
        if (rec.snap.status != RequestLifecycleStatus::QUEUED || rec.snap.completedAtUs != 0)
            continue;
        if (!rec.scheduledProbe)
            continue;
        std::optional<size_t> scheduled;
        try {
            scheduled = rec.scheduledProbe();
        } catch (...) {
            continue;  // probe failure: leave the request as QUEUED
        }
        if (scheduled && *scheduled > 0) {
            rec.snap.status = RequestLifecycleStatus::RUNNING;
            if (rec.snap.startedAtUs == 0)
                rec.snap.startedAtUs = nowUs();  // first observation as running
        }
    }
}

std::optional<RequestStatusSnapshot> RequestStatusRegistry::query(const std::string& id) {
    std::lock_guard<std::mutex> lock(mtx);
    auto it = idIndex.find(id);
    if (it == idIndex.end())
        return std::nullopt;
    refineQueuedLocked();
    auto& rec = records.at(it->second);
    RequestStatusSnapshot snap = rec.snap;

    // Queue position: 1-based index among in-flight requests ordered by
    // submission. Only meaningful while the request is still in flight.
    if (snap.completedAtUs == 0) {
        uint64_t position = 0;
        for (const auto& [seq, other] : records) {
            if (other.snap.completedAtUs == 0)
                position++;
            if (seq == it->second)
                break;
        }
        snap.queuePosition = position;
    }
    return snap;
}

std::vector<RequestStatusSnapshot> RequestStatusRegistry::listInFlight() {
    std::lock_guard<std::mutex> lock(mtx);
    refineQueuedLocked();
    std::vector<RequestStatusSnapshot> out;
    for (const auto& [seq, rec] : records) {
        if (rec.snap.completedAtUs == 0)
            out.push_back(rec.snap);
    }
    return out;
}

size_t RequestStatusRegistry::size() const {
    std::lock_guard<std::mutex> lock(mtx);
    return records.size();
}

void RequestStatusRegistry::evictOldTerminalLocked() {
    if (records.size() < MAX_RECORDS)
        return;
    // Evict oldest terminal records (in-flight records are never evicted).
    for (auto it = records.begin(); it != records.end() && records.size() >= MAX_RECORDS;) {
        if (it->second.snap.completedAtUs != 0) {
            idIndex.erase(it->second.snap.id);
            it = records.erase(it);
        } else {
            ++it;
        }
    }
}

// ---------------------------------------------------------------------------
// 跨共享库桥接（2026-12-11）
//
// LLM calculator 与 HTTP REST handler 分别链接进 libovms_mediapipe_runtime_shared.so
// 和 ovms 主程序，于是同一个进程里存在**两份** RequestStatusRegistry 静态单例：
// calculator 把请求注册进 .so 里的那份，HTTP 的 /v3/requests 却查主程序那份，
// 结果永远是空列表、按 id 永远 404。
//
// 这里把 .so 里的那份以 C 接口导出（.so 用 -fvisibility=default 编译），主程序的
// handler 通过 dlsym(RTLD_DEFAULT) 取用，从而不改动现有链接结构。
// 返回的字符串由 malloc 分配，调用方负责 free()；未找到返回 nullptr。
// ---------------------------------------------------------------------------
namespace {

const char* lifecycleToStringBridge(RequestLifecycleStatus status) {
    switch (status) {
        case RequestLifecycleStatus::QUEUED: return "queued";
        case RequestLifecycleStatus::RUNNING: return "running";
        case RequestLifecycleStatus::COMPLETED: return "completed";
        case RequestLifecycleStatus::FAILED: return "failed";
    }
    return "unknown";
}

int64_t nowUsLocal() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

void writeStr(rapidjson::Writer<rapidjson::StringBuffer>& w, const std::string& v) {
    w.String(v.c_str(), static_cast<rapidjson::SizeType>(v.size()));
}

std::string serializeStatusList() {
    auto& registry = RequestStatusRegistry::instance();
    auto inFlight = registry.listInFlight();
    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    writer.StartObject();
    writer.String("in_flight");
    writer.Uint64(inFlight.size());
    writer.String("requests");
    writer.StartArray();
    for (const auto& snap : inFlight) {
        writer.StartObject();
        writer.String("id");
        writeStr(writer, snap.id);
        writer.String("model");
        writeStr(writer, snap.model);
        writer.String("status");
        writer.String(lifecycleToStringBridge(snap.status));
        writer.String("queue_position");
        writer.Uint64(snap.queuePosition);
        writer.String("submitted_at_us");
        writer.Int64(snap.submittedAtUs);
        writer.String("wait_ms");
        const int64_t now = nowUsLocal();
        const int64_t startOrNow = snap.startedAtUs > 0 ? snap.startedAtUs : now;
        writer.Int64((startOrNow - snap.submittedAtUs) / 1000);
        writer.EndObject();
    }
    writer.EndArray();
    writer.EndObject();
    return std::string(buffer.GetString(), buffer.GetSize());
}

std::optional<std::string> serializeStatusOne(const std::string& id) {
    auto& registry = RequestStatusRegistry::instance();
    auto snapshot = registry.query(id);
    if (!snapshot.has_value())
        return std::nullopt;
    const auto& snap = *snapshot;
    const int64_t now = nowUsLocal();
    const int64_t startOrNow = snap.startedAtUs > 0 ? snap.startedAtUs : now;

    rapidjson::StringBuffer buffer;
    rapidjson::Writer<rapidjson::StringBuffer> writer(buffer);
    writer.StartObject();
    writer.String("id");
    writeStr(writer, snap.id);
    writer.String("model");
    writeStr(writer, snap.model);
    writer.String("status");
    writer.String(lifecycleToStringBridge(snap.status));
    writer.String("queue_position");
    if (snap.queuePosition > 0) writer.Uint64(snap.queuePosition); else writer.Null();
    writer.String("in_flight");
    writer.Uint64(registry.listInFlight().size());
    writer.String("submitted_at_us");
    writer.Int64(snap.submittedAtUs);
    writer.String("scheduled_at_us");
    if (snap.scheduledAtUs > 0) writer.Int64(snap.scheduledAtUs); else writer.Null();
    writer.String("started_at_us");
    if (snap.startedAtUs > 0) writer.Int64(snap.startedAtUs); else writer.Null();
    writer.String("completed_at_us");
    if (snap.completedAtUs > 0) writer.Int64(snap.completedAtUs); else writer.Null();
    writer.String("wait_ms");
    writer.Int64((startOrNow - snap.submittedAtUs) / 1000);
    writer.String("ttft_ms");
    if (snap.ttftUs >= 0) writer.Int64(snap.ttftUs / 1000); else writer.Null();
    writer.String("error");
    if (snap.error.empty()) writer.Null(); else writeStr(writer, snap.error);
    writer.EndObject();
    return std::string(buffer.GetString(), buffer.GetSize());
}

char* dupString(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (!out) return nullptr;
    std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}

}  // namespace

extern "C" {

// 由 libovms_mediapipe_runtime_shared.so 导出，供 ovms 主程序的 REST handler 调用。
// 显式 visibility：本库用 -fvisibility=hidden 编译，不加这个 dlsym 找不到。
__attribute__((visibility("default"))) char* ovms_status_list_json(void) {
    try {
        return dupString(serializeStatusList());
    } catch (...) {
        return nullptr;
    }
}

__attribute__((visibility("default"))) char* ovms_status_request_json(const char* id) {
    try {
        if (!id) return nullptr;
        std::fprintf(stderr, "[status-bridge] query id=%s registry_size=%zu\n", id,
                     RequestStatusRegistry::instance().size());
        std::fflush(stderr);
        auto one = serializeStatusOne(std::string(id));
        if (!one.has_value()) return nullptr;
        return dupString(*one);
    } catch (...) {
        return nullptr;
    }
}

}  // extern "C"

}  // namespace ovms
