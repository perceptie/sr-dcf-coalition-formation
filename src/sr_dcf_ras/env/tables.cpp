#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

// One source per output row. Distances use doubles internally for stable ties.
extern "C" void routes(int n, const int32_t* neighbors, int source, float* out, int8_t* first) {
    using Item = std::pair<double, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> queue;
    std::vector<double> dist(n, std::numeric_limits<double>::infinity());
    std::fill(first, first + n, -1);
    dist[source] = 0;
    queue.emplace(0, source);
    while (!queue.empty()) {
        auto [cost, u] = queue.top();
        queue.pop();
        if (cost > dist[u] + 1e-10) continue;
        for (int k = 0; k < 8; ++k) {
            int v = neighbors[8*u+k];
            if (v < 0) continue;
            double next = cost + (k < 4 ? 0.4 : 0.4 * std::sqrt(2.));
            if (next < dist[v] - 1e-10) {
                dist[v] = next;
                first[v] = u == source ? k : first[u];
                queue.emplace(next, v);
            }
        }
    }
    std::copy(dist.begin(), dist.end(), out);
}

