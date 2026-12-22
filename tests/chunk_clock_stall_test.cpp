// ChunkClock must survive a camera clock that is still settling when the
// recording starts: the first frames repeat one stale timestamp, then the
// timestamp leaps to PTP time (seen with unattended --record-seconds runs,
// which start recording right after the camera opens). Every frame must still
// count as exactly one frame, so chunk = frame number / frames_per_chunk.
//
// Build + run:  tests/run_chunk_clock_test.sh
#include "../src/recording_chunks.h"
#include <cstdio>
#include <string>

void chown_to_invoking_user(const std::string &, bool) {}

static int run(const char *name, int stalled, long long leap_ns) {
    const int fps = 40;
    const long long P = 25000000;
    const double chunk_s = 20.0;
    const long long fpc = 800, total = 4000;
    ChunkClock clk;
    clk.configure(chunk_s, fps);
    unsigned long long ts = 1797957106872213428ULL;
    long long wrong = 0;
    for (long long k = 0; k < total; k++) {
        if (k == stalled)
            ts += leap_ns; // clock set to PTP time
        else if (k > stalled)
            ts += P + (k % 3) - 1; // normal frames, +-1 ns jitter
        int c = clk.chunk_of(ts, 0);
        if (c != (int)(k / fpc))
            wrong++;
    }
    printf("%-44s %s (%lld wrong of %lld)\n", name, wrong ? "FAIL" : "ok",
           wrong, total);
    return wrong ? 1 : 0;
}

int main() {
    int bad = 0;
    bad += run("no stall", 0, 0);
    bad += run("83 stalled frames, then 22 min leap", 83, 1361LL * 1000000000LL);
    bad += run("157 stalled frames, then 4.5 s leap", 157, 4500000000LL);
    bad += run("521 stalled frames, then 4.5 s leap", 521, 4500000000LL);
    bad += run("5 stalled frames, backwards 2 s", 5, -2000000000LL);
    puts(bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
