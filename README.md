# VLC STAR-RIS Meta-DRL

Meta-learning Soft Actor-Critic (first-order MAML) for STAR-RIS-aided visible light
communication with positioning and illumination constraints. It includes a desktop
app that runs the simulations and creates the paper figures.

## Windows app (no Python needed)

1. Open the repository on GitHub, go to the **Actions** tab and click the latest
   **Build Windows app** run that shows a green check mark.
2. Under **Artifacts**, download **VLC_STAR_RIS_Windows** and unzip it. If GitHub gives
   you a zip inside a zip, unzip that one as well.
3. Open the `VLC_STAR_RIS` folder and double-click **`VLC_STAR_RIS.exe`**.
   If Windows SmartScreen warns about an unknown publisher, click
   *More info → Run anyway* (the app is not code-signed).
4. In the **Run** tab, choose a training length and click **Run simulation + generate figures**.
5. The **Figures** tab shows the results. **Open PDF** opens the vector version for your paper.

Results go to `Documents\VLC_STAR_RIS_Results` (you can change this in the app):

| Folder     | Contents                                                       |
|------------|----------------------------------------------------------------|
| `plots/`   | 11 figures (`fig1`…`fig10`, `fig_paper_summary`) as PDF and PNG |
| `results/` | raw data (`.npz`) behind every figure                          |
| `tmp/`     | saved neural-network weights                                   |

Training lengths: **Quick** checks that everything works (about 1 min). **Standard** takes
2–5 min. **Full / paper** runs 200 meta-episodes (30–90 min) and is the one to use for
publication figures.

## Build the .exe yourself on Windows

Install Python 3.12 from python.org and tick *Add Python to PATH* during setup. Then
double-click `build_windows.bat`. It produces `dist\VLC_STAR_RIS\VLC_STAR_RIS.exe` and
`VLC_STAR_RIS_Windows.zip`.

## Run from source (any OS)

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py                                   # desktop app
python run_integration_test.py --preset full    # command line: simulations
python generate_plots.py                        # command line: figures
```

## Code map

| File | Role |
|------|------|
| `vlc_system.py` | VLC physics: Lambertian channels, STAR-RIS, noise, IM/DD rate, positioning, illumination |
| `vlc_environment.py` | RL environment (state, action mapping, reward) |
| `vlc_networks.py`, `vlc_buffer.py`, `vlc_agent.py` | SAC networks, task-indexed replay buffer, FOMAML agent |
| `vlc_tasks.py` | Random room/channel task generator |
| `main_vlc.py` | Standalone meta-training script |
| `run_integration_test.py` | Full test and data-collection pipeline |
| `generate_plots.py` | IEEE-style figures |
| `app.py`, `vlc_app.spec` | Desktop app and its PyInstaller build recipe |
