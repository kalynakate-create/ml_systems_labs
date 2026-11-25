**Topic:** On-device beat and tempo tracking for a real-time practice metronome for rock drummers/
musicians — detects the exact timestamp of every beat (and downbeat) in a live audio stream and
estimates tempo (BPM), running entirely on a wearable/embedded device with no cloud round-trip, so
a musician playing along gets instant feedback. This is a frame-level sequence-labeling problem
(is there a beat at this instant, yes/no, for every frame of audio), not single-label
classification — meaningfully harder than tagging a whole clip with one label.

**Dataset:** Harmonix Set — 912 full-length Western pop/rock songs with human-annotated beat,
downbeat, and song-structure (verse/chorus/bridge) timestamps. Real full-length rock/pop tracks,
not short clips, and the task is temporal event detection rather than classification, so the
model needs to process a spectrogram sequence and output a beat/no-beat decision per time frame.

**Student:** Kalyna Kateryna, ID 72354
