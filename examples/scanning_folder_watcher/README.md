# Continuous Pokémon scanning with a Ricoh fi-8170

[The scanner example](example_scanning_folder_watcher.py) watches a folder
and appends one CSV row per image. The scanning application controls the feeder.

1. In PaperStream Capture on Windows, create a Batch Scan job named `Pokemon`.
   Select the fi-8170 and save directly into `scans/` under the repo root.
   Disable batch subfolders because the watcher only reads the top level.
   Start with simplex color at 300 dpi, automatic
   cropping and deskew, and one JPEG or PNG per card front. Check the first
   image for a tight crop since this example skips corner detection.
2. Use unique filenames across jobs, such as a batch prefix plus a zero-padded
   [Page Counter](https://fi-faq.pfu.ricoh.com/hc/en-us/articles/13571043538073-Occasionally-PaperStream-Capture-shows-the-SX03068Q-error-and-only-one-file-is-created-How-can-I-fix-it).
3. Run the watcher from the repo root and wait for the `Watching` message.

   ```bash
   python examples/scanning_folder_watcher/example_scanning_folder_watcher.py scans --csv cards.csv
   ```

4. Load the feeder and select the `Pokemon` job in PaperStream Capture.
   Alternatively, launch the saved job from a second Windows Command Prompt
   using the [PaperStream command-line options](https://origin.pfultd.com/downloads/IMAGE/manual/psc/PSC_UG_EN.pdf#page=60).
   Adjust the executable path if your installation differs.

   ```cmd
   "C:\Program Files (x86)\fiScanner\PaperStream Capture\PFU.PaperStream.Capture.exe" /DocType:Pokemon /Exit
   ```

   If the review window appears, click **Complete Batch** to save the images.
   The watcher only sees saved files, so results may arrive a batch at a time.
   `/Exit` closes PaperStream after the job. Run the command again for each batch.

For one-at-a-time feeding, select [Manual Continuous Mode](https://origin.pfultd.com/downloads/IMAGE/manual/fi-81x0/OG/en/L_OG/L_OG/topic/scan_manual.html)
in fi-8170 menu 16 and set the timeout in menu 17. The watcher stays active
between jobs and processes images as soon as the app saves them and they settle.
Press Ctrl+C to stop. Add `--once` for a completed batch.

Review the top candidate against the scan, especially when the runner-up score
is close. Scores measure similarity, not probability. Restarting skips filenames
already in the CSV, including errors. To retry a failed scan, save a corrected
image with a new filename.
