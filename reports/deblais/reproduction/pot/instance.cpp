// Writes an instance of ../bonneel/instance.h to a file, for a solver that is
// called from Python: the 2 n coordinates of each cloud, then the n masses of
// each, as binary64 numbers in the byte order of the machine.
//   instance N SEED shared|distinct FILE
#include "../bonneel/instance.h"

int main(int argc, char **argv) {
  if (argc != 5) {
    std::fprintf(stderr, "usage: %s N SEED shared|distinct FILE\n", argv[0]);
    return 2;
  }
  const Instance I = instanceFromArguments(4, argv);
  std::FILE *file = std::fopen(argv[4], "wb");
  if (!file) return 1;
  bool ok = true;
  for (const std::vector<double> *v : {&I.x, &I.y, &I.a, &I.b})
    ok = ok && std::fwrite(v->data(), sizeof(double), v->size(), file) == v->size();
  ok = std::fclose(file) == 0 && ok;
  std::printf("instance=%016llx n=%d\n", (unsigned long long)fingerprint(I), I.n);
  return ok ? 0 : 1;
}
