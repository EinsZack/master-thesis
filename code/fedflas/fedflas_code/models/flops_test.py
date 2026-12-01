import time

def float_benchmark(num_iterations):
    a = 1.0
    start_time = time.time()
    for _ in range(num_iterations):
        a += 0.1
    end_time = time.time()
    return num_iterations / (end_time - start_time)

num_iterations = 2 * 10**8  # 根据设备能力调整
performance = float_benchmark(num_iterations)
print(f"浮点计算性能: {performance:.2f} 次/秒")
