#ifndef VSI_UTIL_H
#define VSI_UTIL_H

#include <stddef.h>
#include <stdio.h>
#include <time.h>

static inline double elapsed_sec(struct timespec start, struct timespec end) {
    return (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) / 1e9;
}

static inline void print_progress(const char *tag, size_t done, size_t total, int *last_pct) {
    int pct = (total > 0) ? (int)(((unsigned long long)done * 100ULL) / total) : 100;
    if (pct > 100) {
        pct = 100;
    } else if (pct < 0) {
        pct = 0;
    }

    if (pct == *last_pct) {
        return;
    }
    *last_pct = pct;

    const int width = 30;
    int filled = (pct * width) / 100;
    char bar[31];
    for (int i = 0; i < width; i++) {
        bar[i] = (i < filled) ? '#' : '.';
    }
    bar[width] = '\0';

    double done_mb = (double)done / (1024.0 * 1024.0);
    double total_mb = (double)total / (1024.0 * 1024.0);
    printf("\r[%s] [%s] %3d%% (%.2f / %.2f MB)", tag, bar, pct, done_mb, total_mb);
    fflush(stdout);
}

static inline void print_summary(const char *tag, size_t total_bytes, double secs) {
    if (secs < 1e-9) {
        secs = 1e-9;
    }
    double ms = secs * 1000.0;
    double mb = (double)total_bytes / (1024.0 * 1024.0);
    double mb_per_sec = mb / secs;
    double mbps = ((double)total_bytes * 8.0) / (secs * 1e6);

    printf("[%s] Transfer complete: %zu bytes in %.2f ms (%.2f MB/s, %.2f Mbps)\n",
           tag, total_bytes, ms, mb_per_sec, mbps);
}

#endif // VSI_UTIL_H
