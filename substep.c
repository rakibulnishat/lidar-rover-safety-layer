/* Physics substeps with a contact check after each one: same as the Python loop in navsim/env.py, for layouts without
   moving obstacles. Returns 1 when a robot geom touched a hazard (and stops there), else 0. */
#include <mujoco/mujoco.h>
int substeps(const mjModel* m, mjData* d, int n, const unsigned char* robot, const unsigned char* hazard) {
  for (int i = 0; i < n; i++) {
    mj_step(m, d);
    for (int k = 0; k < d->ncon; k++) {
      int a = d->contact[k].geom[0], b = d->contact[k].geom[1];
      if (a < 0 || b < 0) continue;
      if ((robot[a] && hazard[b]) || (robot[b] && hazard[a])) return 1;
    }
  }
  return 0;
}
