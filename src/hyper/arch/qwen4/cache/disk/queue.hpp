// src/hyper/arch/qwen4/cache/disk/queue.hpp - one NVMe job queue for cold experts and the PLE.
//
// Both cold readers draw on the same device, so they share one ordering rule: a job that unblocks
// the token being produced goes first, and a bulk or speculative job waits behind it.  That is the
// only scheduling decision here, and it is the caller's to make by setting the job's priority.
//
// The queue is a plain, bounded host object.  It owns no thread and no device handle: the caller
// issues a job, takes the next one to run, drives the transfer, then reports it complete and
// drains completions.  issue() returns false at the in-flight bound rather than growing without
// limit or silently dropping a job; a refusal is visible to the caller.
//
// No CUDA, no device type, no global state.  A host test can drive it with no card and no NVMe.
#ifndef CACHE_DISK_QUEUE_HPP
#define CACHE_DISK_QUEUE_HPP

#include <cstddef>
#include <cstdint>
#include <vector>

namespace hyper {
namespace disk {

// Lower runs first.  Token work unblocks the current token; Bulk is a cold expert or a read the
// answer does not wait on.
enum class Priority { Token = 0, Bulk = 1 };

// Which cold reader the job belongs to.  The queue orders by priority, not by kind; kind is kept
// so a caller can route the completion back to the reader that issued it.
enum class JobKind { Expert = 0, Ple = 1 };

struct Job {
    std::uint64_t id = 0;    // the caller's identifier; complete() and drain() speak it
    Priority priority = Priority::Bulk;
    JobKind kind = JobKind::Expert;
    std::uint64_t tag = 0;   // the platform's I/O tag (see bounce.hpp)
    std::uint64_t offset = 0;
    std::size_t bytes = 0;
};

class Queue {
public:
    // max_in_flight is the bound on issued-but-not-completed jobs.  A value below 1 is raised to
    // 1 so the queue always accepts one job.
    explicit Queue(int max_in_flight);

    // Take a job.  false when the in-flight bound is reached; the job is then not queued at all.
    bool issue(const Job& job);

    // Next job to run: per-token work before bulk, FIFO within a priority.  false when nothing is
    // waiting.  A taken job is still in flight until complete().
    bool take(Job& out);

    // Mark an in-flight job done and queue its completion for drain().  false for an unknown id.
    bool complete(std::uint64_t id);

    // Pop the oldest completion.  false when none is waiting.  Caller drives this after complete().
    bool drain(Job& out);

    int in_flight() const { return static_cast<int>(active_.size()); }
    int waiting() const { return static_cast<int>(pending_.size()); }
    int completed() const { return static_cast<int>(done_.size()); }
    int capacity() const { return cap_; }

private:
    int cap_;
    std::vector<Job> pending_;      // issued, not yet taken
    std::vector<Job> active_;       // issued, not yet completed (taken or still pending)
    std::vector<Job> done_;         // completed, waiting for drain
};

}  // namespace disk
}  // namespace hyper

#endif  // CACHE_DISK_QUEUE_HPP
