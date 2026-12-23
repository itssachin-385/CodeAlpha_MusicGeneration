# Music Generation with AI

Simple LSTM-based music generator using PyTorch and MIDIUtil. Made as part of my CodeAlpha AI internship task.

What it does:
- Learns sequential patterns from a sample C-major melody
- Trains a lightweight PyTorch LSTM neural network
- Generates a new 36-note melody and exports it as `generated_music.mid`

How to run:
1. Install dependencies:
   pip install torch midiutil numpy
2. Run the script:
   python music_generator.py
3. Play `generated_music.mid` in any MIDI player.