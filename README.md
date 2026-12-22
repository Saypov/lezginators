# Lezginators

A personal web app for learning lezginka with on-device pose analysis.

- **Practice:** record with the camera or upload a clip. MediaPipe Pose tracks 33 body points on the phone (nothing is uploaded) and scores the attempt.
- **With a reference clip** for a move: frame-by-frame comparison using dynamic time warping, so a different speed still lines up. Mirrored attempts (other side) are detected. Tips include timestamps.
- **Without a reference:** posture checks (upright torso, head up, arms at shoulder height, classic one-out/one-bent arms) and foot-lift tempo.
- **Learn:** lessons made of a full dance video plus ordered steps. Each step has a photo (uploaded or grabbed from the video), a note and an optional start/end in the video. Learning mode goes through them in order, with looping, slow motion and mirroring. Videos and photos stay on the device (IndexedDB `lezginators-lessons`); names, notes, times and progress sync.
- **Home:** Qazaq ball countdown, weekly minutes, practice log.
- **Sync:** Firebase Auth (email/password) + Firestore, one document per user at `users/{uid}/app/state`. Reference *videos* stay on the device (IndexedDB); only their pose data syncs.

Files: `index.html` (app), `analysis.js` (pose maths), `vendor/mediapipe/` (MediaPipe Tasks Vision 0.10.14, Apache-2.0), `firestore.rules`.
Hosted on GitHub Pages.
