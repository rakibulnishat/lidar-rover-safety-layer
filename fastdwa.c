/* fastdwa.c - nearest obstacle point for every (arc, time) sample of the DWA planner.
   Same arithmetic as navsim/dwa.py's brute-force search, in double precision; returns the index of the nearest point,
   from which Python recomputes the distance with np.hypot, so the planner's numbers do not change. */
void nearest_idx(const double *restrict X, const double *restrict Y, int n,
                 const double *restrict px, const double *restrict py, int m,
                 double *restrict best, long long *restrict idx)
{
    for (int i = 0; i < n; i++) { best[i] = 1e300; idx[i] = 0; }
    for (int p = 0; p < m; p++) {
        const double ax = px[p], ay = py[p];
        const long long pp = p;
        for (int i = 0; i < n; i++) {
            const double dx = X[i] - ax, dy = Y[i] - ay, d2 = dx * dx + dy * dy;
            const int c = d2 < best[i];
            best[i] = c ? d2 : best[i];
            idx[i] = c ? pp : idx[i];
        }
    }
}
