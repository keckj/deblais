/* Runs a program, stops it after a time limit, and reports its peak resident memory.

   usage: peak REPORT LIMIT_SECONDS PROGRAM [ARGUMENTS]

   Linux carries the peak of a process across exec: a program started directly by a driver
   never reports less than the driver occupied when it called exec. This launcher occupies
   about one megabyte, so the peak that wait4 returns for its child is that of the program. */
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

static pid_t child;
static volatile sig_atomic_t expired;
static void stop(int sig) { (void)sig; expired = 1; kill(child, SIGKILL); }

int main(int argc, char** argv) {
  if (argc < 4) return 2;
  child = fork();
  if (child < 0) return 2;
  if (child == 0) { execv(argv[3], argv + 3); _exit(127); }
  struct sigaction action = {0};
  action.sa_handler = stop;
  action.sa_flags = SA_RESTART;
  sigaction(SIGALRM, &action, NULL);
  sigaction(SIGTERM, &action, NULL);
  alarm((unsigned)strtoul(argv[2], NULL, 10));
  int status;
  struct rusage usage;
  if (wait4(child, &status, 0, &usage) != child) return 2;
  alarm(0);
  FILE* report = fopen(argv[1], "w");
  if (!report) return 2;
  fprintf(report, "{\"maxrss_kb\": %ld, \"expired\": %d, \"exited\": %d, \"code\": %d}\n", usage.ru_maxrss, (int)expired,
          WIFEXITED(status) ? 1 : 0, WIFEXITED(status) ? WEXITSTATUS(status) : WTERMSIG(status));
  if (fclose(report)) return 2;
  return 0;
}
