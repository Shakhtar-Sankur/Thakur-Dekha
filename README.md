# Thakur Dekha · ঠাকুর দেখা

**Durga Puja Digital Archive.** Kolkata's pandals 3D-scanned from phone videos and kept on an open world map, long after Dashami.

> ঠাকুর দেখা: দুর্গাপুজোর ডিজিটাল আর্কাইভ। ফোনের ভিডিও থেকে কলকাতার প্যান্ডেলের ত্রিমাত্রিক স্ক্যান, দশমীর পরেও খোলা মানচিত্রে রাখা। কলকাতা, পশ্চিমবঙ্গে তৈরি।

Every year Kolkata's artists build hundreds of extraordinary pandals, and every year they are taken down after Dashami. In 2021 UNESCO inscribed Durga Puja in Kolkata on its list of the Intangible Cultural Heritage of Humanity, yet almost none of this art survives except in photographs. Thakur Dekha keeps it in 3D: anyone with a phone films a pandal, and the archive turns the video into a model you can walk round in a web browser, with credit to the club and the artist.

Built in Kolkata, Paschimbanga.

## Where it stands

The first real scans will be made at **Durga Puja 2027**. This repository holds the groundwork:

| Part | State |
|---|---|
| Camera solve: video → frames → where the camera was for each frame | Built and tested (results below) |
| 3D model: Gaussian splats trained on a GPU, exported for the web | Built; first full run still to be done on Colab |
| Website: map of scans, 3D viewer, বাংলা / English | Built and tested with a test scan |
| Filming guide, letter to clubs, consent form (বাংলা / English) | Written, in `guides/` |

## How a scan is made

1. **Film.** One slow, continuous walk round the pandal, 1–3 minutes ([filming guide](guides/filming-guide.md)).
2. **Camera solve** (`pipeline/solve_cameras.py`, runs on any computer):
   - keeps the sharpest frame from each half-second;
   - finds matching points between neighbouring frames, and works out where the camera stood for each frame (using COLMAP through pycolmap);
   - straightens the lens bending.
3. **Walk check.** A video is one continuous walk, so a frame that jumps far from its neighbours must be wrong. Pandals are often symmetric, and that can make the solver place a frame at the wrong end of the walk. The script splits the walk wherever such a jump happens, and keeps the longest unbroken stretch.
4. **3D model** (`pipeline/train_splat.py`, needs a GPU):
   - trains Gaussian splats with the gsplat library, holding back every 8th frame so the model is scored on frames it never saw;
   - exports a standard `.ply`, plus a compact `.splat` file for the website.

The whole process runs in one free Colab notebook: [`notebooks/pandal_to_3d.ipynb`](notebooks/pandal_to_3d.ipynb).

## Tests so far

The camera solve was tested on a computer-drawn pandal scene filmed in a 240° walk. Because the scene is drawn by computer, the true camera position for every frame is known.

| Test video | Frames | Cameras placed | Removed by walk check | Error vs true position |
|---|---|---|---|---|
| Clean | 40 | 37 | 3 | 2 mm median, 4 mm worst, over a 13 m walk |
| Rough: blur, noise, low light, heavy compression | 40 | 36 | 4 | 9 mm median, 17 mm worst, over a 13 m walk |

Before the walk check was added, the clean video placed 3 frames up to 10 m from where they should have been. The test scene is left-right symmetric, and the start and end of the walk looked alike. The walk check removed all three.

What these tests do **not** show yet:
- how well a real phone video of a real pandal works;
- the quality of the trained 3D model, which needs a GPU.

Both come next: a first test on Colab with a real video of any statue or building.

The test scene, its true camera positions, the comparison script and both results are in `tests/`. To repeat the test, run `node tests/render.js` inside `tests/`, build a video from the frames with ffmpeg, then run `pipeline/solve_cameras.py` and `tests/check_against_truth.py`.

## The website

The website (`index.html`, `viewer.html`, `data/`, `scans/`) is plain HTML with no build step:
- a MapLibre map of Kolkata, with each scan pinned where the pandal stood;
- a 3D viewer for each scan (GaussianSplats3D, MIT licence);
- a বাংলা / English switch, which opens in Bengali if the browser's language is Bengali.

To try it, serve the folder and open it:

```
python3 -m http.server 8000
```

Each scan is one entry in `data/scans.json`: club, area, theme, artists and licence, each in Bengali and English. The only entry now is the test scene, clearly marked as a test.

## Permission and credit

- Nothing is filmed or published without written permission from **both the club and the artist** ([letter](guides/club-letter.md), [consent form](guides/consent-form.md)).
- The club and the artist choose how their scan is shared: open (CC BY 4.0), open non-commercial (CC BY-NC 4.0), view only, or archive only.
- Every scan carries their credit, and a scan is removed from the website on request.

## Still to decide

- **Storage.** A scan is roughly 5–30 MB, and GitHub Pages holds about 1 GB in all. Once there are more than a few dozen scans, the files will need a home built for large data.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Scans:** each scan is under the licence its club and artist chose, shown with the scan.
- **Map data:** © OpenStreetMap contributors.
