"""Side-by-side 3D video: the frozen policy alone (left) and with safety layer v2 (right) on the example layouts.
Blue trail: the policy drives. Orange trail: the DWA planner has taken over. Real simulation runs; played at 5x speed."""
import os, sys, json, subprocess
os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
import numpy as np, torch
from PIL import Image, ImageDraw, ImageFont
import matplotlib
from stable_baselines3 import PPO
import sim_render as SR, run_examples as RE, step3_online as S3
from navsim import make_layout, TEST_FAMILIES
W, H, TOP, BOT, FPS, EVERY = 640, 520, 56, 44, 25, 2
FONT = os.path.join(matplotlib.get_data_path(), "fonts/ttf/DejaVuSans.ttf")
F1, F2 = ImageFont.truetype(FONT, 24), ImageFont.truetype(FONT, 19)
NAME = {"clutter": "Clutter", "corridor": "Corridor", "deadend": "Dead end", "moving": "Moving obstacles", "slip": "Slippery floor", "low": "Low obstacles"}
BLUE, ORANGE = (0, .35, .75, 1), (.88, .40, 0, 1)


def record(model, fam, seed, kind):
    shot = SR.Shot(make_layout(fam, seed), W, H, sc=1.0)
    cam, frames, last = shot.camera([-.1, .1, -.2], 11.2, 118, -52), [], [None]

    def on_step(env, near):
        x, y, _ = env.pose()
        if last[0] is not None:
            shot.beams.append(((*last[0], .02), (x, y, .02), ORANGE if near else BLUE, .022))
        last[0] = (x, y)
        if env.t % EVERY == 0:
            shot.copy_state(env)
            frames.append((shot.render(cam), env.t, near))
    env, df, out = RE.drive(model, fam, seed, kind, on_step)
    shot.copy_state(env); frames.append((shot.render(cam), env.t, False)); shot.close()
    return frames, out, env.t


def main(path="videos/example_runs.mp4"):
    torch.set_num_threads(1)
    model = PPO.load(S3.pretrained(0), device="cpu"); sel = json.load(open("paper/example_layouts.json"))
    size = (2 * W, TOP + H + BOT)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(FPS), "-i", "-",
                           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", "-movflags", "+faststart", path], stdin=subprocess.PIPE)
    keep = {}
    for fam in TEST_FAMILIES:
        runs = [record(model, fam, sel[fam], k) for k in (None, "v2")]
        n = max(len(r[0]) for r in runs)
        for i in range(n + 40):
            im = Image.new("RGB", size, "white"); d = ImageDraw.Draw(im)
            d.text((W, 6), NAME[fam], font=F1, fill="black", anchor="mt")
            for k, (fr, out, t_end) in enumerate(runs):
                a, t, near = fr[min(i, len(fr) - 1)]
                im.paste(Image.fromarray(a), (k * W, TOP))
                d.text((k * W + W // 2, 34), ("Policy alone", "Policy with safety layer")[k], font=F2, fill="black", anchor="mt")
                over = i >= len(fr) - 1
                msg = (f"Crashed after {t_end / 10:.1f} s" if out == "collision" else f"Reached the goal in {t_end / 10:.1f} s") if over else (
                    f"{t / 10:.1f} s   planner drives" if near else f"{t / 10:.1f} s   policy drives")
                d.text((k * W + W // 2, TOP + H + 12), msg, font=F2, fill=(170, 60, 0) if (near and not over) or (over and out == "collision") else (0, 70, 140), anchor="mt")
            d.line((W, 32, W, size[1]), fill=(180, 180, 180), width=2)
            ff.stdin.write(im.tobytes())
        im.save(f"paper/renders/video_last_{fam}.png"); keep[fam] = n
        print(fam, sel[fam], [(r[1], r[2]) for r in runs])
    ff.stdin.close(); ff.wait()
    print("saved", path, round(os.path.getsize(path) / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
