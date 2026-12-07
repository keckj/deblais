/* Preloaded into a program (LD_PRELOAD): when the program asks for its own resource usage, this
   library first writes, to the file named by RESIDENT_REPORT, the resident memory of the process
   at that moment as Linux gives it in two ways:

     counted_rss_kb, counted_hwm_kb   VmRSS and VmHWM of /proc/self/status, which come from the
                                      counters of the kernel;
     mapped_rss_kb                    Rss of /proc/self/smaps_rollup, for which the kernel walks
                                      the page tables of the process.

   Since Linux 6.2 the counters are kept per processor and folded into a total by batches. The
   peak that wait4 and getrusage return is taken from that total, so it is approximate; the walk
   of the page tables is not. For VmRSS the kernel of the nodes used here (Linux 6.12.118) sums the
   counters of all processors instead of reading the total, which is exact too, and its VmHWM is
   the larger of that sum and of the approximate peak. The programs of this directory ask for their
   usage once, when the solve has returned and its result is still in memory. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/resource.h>
#include <unistd.h>

static char text[1 << 16];

static long field(const char* path, const char* name) {
  const int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  size_t size = 0;
  for (ssize_t got; size + 1 < sizeof text && (got = read(fd, text + size, sizeof text - 1 - size)) > 0;) size += (size_t)got;
  close(fd);
  text[size] = 0;
  for (const char* line = text; line; line = strchr(line, '\n'), line += line != NULL)
    if (!strncmp(line, name, strlen(name))) return strtol(line + strlen(name), NULL, 10);
  return -1;
}

int getrusage(__rusage_who_t who, struct rusage* usage) {
  static int (*next)(__rusage_who_t, struct rusage*);
  static int written;
  if (!next) next = (int (*)(__rusage_who_t, struct rusage*))dlsym(RTLD_NEXT, "getrusage");
  const char* report = getenv("RESIDENT_REPORT");
  if (report && !written && who == RUSAGE_SELF) {
    written = 1;
    const long counted = field("/proc/self/status", "VmRSS:");
    const long mapped = field("/proc/self/smaps_rollup", "Rss:");
    const long peak = field("/proc/self/status", "VmHWM:");
    char line[160];
    const int length = snprintf(line, sizeof line, "{\"counted_rss_kb\": %ld, \"mapped_rss_kb\": %ld, \"counted_hwm_kb\": %ld}\n", counted, mapped, peak);
    const int fd = open(report, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0 || write(fd, line, (size_t)length) != length || close(fd)) _exit(125);
  }
  return next(who, usage);
}
