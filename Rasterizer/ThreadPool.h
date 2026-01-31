#pragma once
#include <vector>
#include <queue>
#include <deque>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <functional>
#include <atomic>
#include <memory>

class ThreadPool {
    struct Worker {
        std::thread thread;
        std::deque<std::function<void()>> queue;
        std::mutex mutex;
        std::condition_variable cv;
    };

    std::vector<std::unique_ptr<Worker>> workers;
    std::atomic<size_t> next_worker_index{ 0 };
    std::atomic<bool> stop{ false };

public:
    ThreadPool(int threads) {
        for (int i = 0; i < threads; ++i) {
            workers.push_back(std::make_unique<Worker>());
        }

        for (int i = 0; i < threads; ++i) {
            workers[i]->thread = std::thread([this, i, threads] {
                Worker& my_worker = *workers[i];
                while (true) {
                    std::function<void()> task;
                    bool found = false;

                    // local queue
                    {
                        std::unique_lock<std::mutex> lock(my_worker.mutex);
                        if (!my_worker.queue.empty()) {
                            task = std::move(my_worker.queue.front());
                            my_worker.queue.pop_front();
                            found = true;
                        }
                    }

                    // Work stealing from the back of the otherWorker's queue
                    if (!found) {
                        for (int n = 1; n < threads; ++n) {
                            if (stop) break;
                            int otherId = (i + n) % threads;
                            Worker& otherWorker = *workers[otherId];
                            //skip locked ones
                            if (otherWorker.mutex.try_lock()) {
                                if (!otherWorker.queue.empty()) {
                                    task = std::move(otherWorker.queue.back());
                                    otherWorker.queue.pop_back();
                                    found = true;
                                }
                                otherWorker.mutex.unlock();
                                if (found) break; 
                            }
                        }
                    }

                    if (found) {
                        task();
                    }
                    else {
                        // return if called stop and all work done
                        std::unique_lock<std::mutex> lock(my_worker.mutex);
                        if (stop && my_worker.queue.empty()) return;

                        if (my_worker.queue.empty()) {
                            my_worker.cv.wait(lock, [&] {
                                return stop || !my_worker.queue.empty(); //prevent spurious wakeup
                                });
                        }                    
                    }
                }
            });
        }
    }

    void enqueue(std::function<void()> task) {
        // Round-robin distribution to load balance initially
        size_t idx = next_worker_index.fetch_add(1, std::memory_order_relaxed) % workers.size();
        Worker& worker = *workers[idx];
        {
            std::lock_guard<std::mutex> lock(worker.mutex);
            worker.queue.push_back(std::move(task));
        }
        worker.cv.notify_one();
    }

    ~ThreadPool() {
        stop = true;
        for (auto& worker : workers) {
            worker->cv.notify_all();
        }
        for (auto& worker : workers) {
            if (worker->thread.joinable())
                worker->thread.join();
        }
    }
};