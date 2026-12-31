"""Short GIF for the repository page: two parts of the example video (dead end, low obstacles)."""
import subprocess, sys
v = "videos/example_runs.mp4"
def part(t0, t1): return f"trim=start={t0}:end={t1},setpts=PTS-STARTPTS"
a, b, c, d = map(float, sys.argv[1:5])
f = f"[0:v]split[x][y];[x]{part(a, b)}[p];[y]{part(c, d)}[q];[p][q]concat=n=2:v=1,fps=10,scale=860:-1:flags=lanczos,split[s][t];[s]palettegen=max_colors=96[pal];[t][pal]paletteuse=dither=none"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", v, "-filter_complex", f, "docs/examples.gif"], check=True)
