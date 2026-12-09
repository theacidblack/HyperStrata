#include "queue.hpp"

#include <algorithm>

namespace hyper {
namespace disk {

Queue::Queue(int max_in_flight) : cap_(max_in_flight < 1 ? 1 : max_in_flight) {}

bool Queue::issue(const Job& job) {
    if (static_cast<int>(active_.size()) >= cap_) return false;
    // Stable priority order: insert after every job of the same or lower priority (higher value)
    // and before the first one of a higher priority (lower value).  Same priority stays FIFO.
    auto at = std::find_if(pending_.begin(), pending_.end(),
                           [&](const Job& other) { return other.priority > job.priority; });
    pending_.insert(at, job);
    active_.push_back(job);
    return true;
}

bool Queue::take(Job& out) {
    if (pending_.empty()) return false;
    out = pending_.front();
    pending_.erase(pending_.begin());
    return true;
}

bool Queue::complete(std::uint64_t id) {
    auto a = std::find_if(active_.begin(), active_.end(),
                          [&](const Job& job) { return job.id == id; });
    if (a == active_.end()) return false;
    const Job job = *a;
    active_.erase(a);
    // A job may be completed before it is taken (a cancelled or refused transfer); drop it from
    // the waiting list too so take() never hands out a completed job.
    auto p = std::find_if(pending_.begin(), pending_.end(),
                          [&](const Job& other) { return other.id == id; });
    if (p != pending_.end()) pending_.erase(p);
    done_.push_back(job);
    return true;
}

bool Queue::drain(Job& out) {
    if (done_.empty()) return false;
    out = done_.front();
    done_.erase(done_.begin());
    return true;
}

}  // namespace disk
}  // namespace hyper
