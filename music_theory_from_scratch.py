# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: mt-py (3.14.0)
#     language: python
#     name: python3
# ---

# %% [markdown] id="iqj1V0Jqi4pl"
# # **Music Theory From the Ground Up**
# ### A hands-on beginner music theory tutorial with Python

# %% [markdown] id="LObbgeTokFSl"
# # Part 0 Intro

# %% [markdown] id="02234b62"
# Most music theory courses hand you a pile of rules: *"the major scale is W-W-H-W-W-W-H," "a major chord is a major third plus a minor third," "the circle of fifths has 12 keys."* You memorize them, they feel arbitrary, and you forget them.
#
# This tutorial takes a different approach. **We ask why each idea works before presenting it as a rule.** It has eleven main parts, moving from a vibrating string toward a short composition:
#
# | Part | Question we answer |
# |---|---|
# | 1 | What *is* a musical note? |
# | 2 | Why do notes repeat every octave? |
# | 3 | Why do some notes sound good together? |
# | 4 | Why are there 12 notes? Why those names? |
# | 5 | What are intervals, and why do they have such strange names? |
# | 6 | Why does the major scale have that weird step pattern? What are modes? |
# | 7 | What are keys, and what is the circle of fifths *really*? |
# | 8 | Where do chords come from? |
# | 9 | Why do chord progressions create tension and release? |
# | 10 | What is rhythm, and what do time signatures mean? |
# | 11 | Put it all together: compose a short piece. |
#
# **How to use this notebook:** run every cell in order (click ▶️ or use the keyboard shortcut `Shift+Enter`).
#
# **Use headphones:** music theory is about *hearing*, and many concepts come with audio. Whenever you see 🎧, press play. Whenever you see 🧪, change the numbers and re-run: experimenting is the point.
#
# This project is inspired by pyTheory's [Music Theory Fundamentals](https://pytheory.org/guide/theory.html) document. [PyTheory](https://pytheory.org/index.html) is a Python music library developed by [Kenneth Reitz](https://kennethreitz.org/).
#
# > PyTheory is a Python library for exploring music theory, composing multi-part arrangements, and exporting them to MIDI, sheet music, or audio — with nothing to install but Python packages. No DAW, no samples, no plugins.
# >
# > -- [PyTheory: Music Theory for Humans](https://pytheory.org/index.html)
#
# Where possible, we'll first build an idea from scratch with plain Python (and some math) so you see how it works, then show what PyTheory can do for you.
#
# This notebook was generated with AI assistance and reviewed by a human. If you find an error, please let me know.

# %% colab={"base_uri": "https://localhost:8080/"} id="xOGTbuYp-0TR" outputId="485106a4-7c03-48a6-9f80-d0413bce7a65"
# If any dependencies are missing, uncomment the appropriate install command and run this cell.
# Colab usually includes NumPy, Matplotlib, and SciPy; PyTheory may still need installation.
# # %pip install -q pytheory
# For a non-Colab environment that is missing multiple packages:
# # %pip install -q pytheory matplotlib numpy scipy

# %% colab={"base_uri": "https://localhost:8080/"} id="977a4ae4" outputId="f6081c7c-61b3-431e-d8ac-7ee05a4d5d3a"
import os
import tempfile
from fractions import Fraction
from math import log2
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Audio, display
from matplotlib.projections.polar import PolarAxes
from pytheory import (
    Chord,
    Duration,
    Interval,
    Key,
    Score,
    Tone,
    TonedScale,
    analyze_progression,
    detect_cadence,
    find_cadences,
)
from pytheory.play import save as _pytheory_save
from pytheory.rhythm import TimeSignature
from scipy.io import wavfile
from scipy.signal import resample_poly

# some matplotlib settings to make plots look nicer in the notebook
plt.rcParams.update({"figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False})

# ---------- tiny helpers so the rest of the notebook stays readable ----------
SR = 44100   # sample rate for the audio we generate ourselves (samples per second)

def T(name):
    """Make a Tone from a name like 'C4' or 'F#3'."""
    return Tone.from_string(name, system="western")

def hear(samples, sr=SR):
    """Play a numpy array of audio samples in the notebook."""
    display(Audio(np.asarray(samples, dtype=float), rate=sr))

def sine(freq, dur=1.0, amp=0.3, fade=0.02):
    """A pure tone, built from scratch with numpy.
    Args:
        freq: frequency in Hz
        dur: duration in seconds
        amp: amplitude (volume of the tone) (0-1)
        fade: fade-in/out time in seconds
    Returns:
        A numpy array of floats in [-1, 1] at our sample rate.
    """

    # create a time array for the duration of the tone
    t = np.arange(int(SR * dur)) / SR

    # generate the sine wave samples for the given frequency and amplitude
    # x(t) = A * sin(2 * pi * f * t)
    x = amp * np.sin(2 * np.pi * freq * t)

    # construct a fade-in and fade-out envelope to avoid clicks
    n = int(SR * fade)
    env = np.ones_like(x)
    env[:n] = np.linspace(0, 1, n)
    env[-n:] = np.linspace(1, 0, n)
    
    # apply the envelope to the sine wave and return the result
    return x * env

def silence(dur):
    return np.zeros(int(SR * dur))

def _render_one(tone, ms, **kw):
    """Render ONE tone with PyTheory and return it as floats in [-1, 1] at our sample rate."""

    # Use a temporary file to save the tone as a WAV file, then read it back in
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        path = f.name

    try:
        _pytheory_save(tone, path, t=ms, **kw)
        sr, data = wavfile.read(path)
    finally:
        # Ensure cleanup always happens, even if an exception occurs during render/read
        if os.path.exists(path):
            os.remove(path)
    
    # Resample to our sample rate and convert to float in [-1, 1]
    # Polyphase resampling is used for better quality when changing sample rates
    return resample_poly(data.astype(float) / 32767, SR, sr)

def render(obj, ms=900, **kw):
    """Render a Tone or Chord to audio samples (piano-like by default).

    For chords we render each note separately and add them ourselves. PyTheory's own
    chord render sums the notes without leaving headroom, so it clips (distorts),
    which sounds like a buzzy "jitter" and a click at the start. Mixing it here with a
    safe peak level of 0.8, plus tiny fades, avoids that.

    As of pyTheory v0.59.0, unlike play_score(), the standalone play() and save()
    functions render raw waveforms directly without passing through the Score master
    bus compressor or limiter.
    """

    # If obj is a Chord, render each tone separately and sum them; otherwise, render the single tone.
    tones = obj.tones if isinstance(obj, Chord) else [obj]
    mix = sum(_render_one(t, ms, **kw) for t in tones)

    # Normalize to a safe peak level
    peak = np.abs(mix).max()
    if peak > 0: mix = mix / peak * 0.8

    # Apply tiny fade-in/out to avoid clicks
    a, b = int(SR * 0.004), int(SR * 0.03)    # 4 ms fade-in, 30 ms fade-out: no clicks
    mix[:a] *= np.linspace(0, 1, a)
    mix[-b:] *= np.linspace(1, 0, b)
    return mix

def play_seq(items, ms=550, gap=0.05):
    """Play a list of Tones/Chords/names one after another."""
    out = []
    for it in items:
        if isinstance(it, str): it = T(it)
        out += [render(it, ms), silence(gap)]
    hear(np.concatenate(out))

def play_together(items, ms=1800):
    """Play several tones at the same time (as a chord)."""
    items = [T(i) if isinstance(i, str) else i for i in items]
    hear(render(Chord(items), ms))

def hear_score(score):
    """Render a PyTheory Score and play it."""
    audio = score.render()
    mono = audio.mean(axis=1) if audio.ndim == 2 else audio
    hear(resample_poly(mono, SR, 44100))

# ---------- a piano-keyboard picture we'll reuse throughout ----------
def keyboard(highlight=(), root=None, labels=None, title="", figsize=(7, 1.9)):
    """Draw one octave (C..C) of piano. `highlight` and `root` are pitch classes 0-11 (C=0)."""
    highlight, labels = set(highlight), labels or {}
    white = [0, 2, 4, 5, 7, 9, 11, 0]
    names = ["C", "D", "E", "F", "G", "A", "B", "C"]
    black = {0: 1, 1: 3, 3: 6, 4: 8, 5: 10}     # after which white key -> pitch class

    _fig, ax = plt.subplots(figsize=figsize)
    for i, pc in enumerate(white):
        col = "#ffd166" if pc in highlight else "white"
        if root is not None and pc == root: col = "#ef476f"
        ax.add_patch(plt.Rectangle((i, 0), 1, 3, fc=col, ec="black", lw=1))
        ax.text(i + .5, .25, labels.get(pc, names[i]) , ha="center", fontsize=9)
    for after, pc in black.items():
        col = "#c98a00" if pc in highlight else "black"
        if root is not None and pc == root: col = "#ef476f"
        ax.add_patch(plt.Rectangle((after + .65, 1.1), .7, 1.9, fc=col, ec="black", lw=1, zorder=3))
        if pc in labels: ax.text(after + 1, 1.3, labels[pc], ha="center", color="white", fontsize=8, zorder=4)
    
    ax.set_xlim(-.05, 8.05)
    ax.set_ylim(0, 3.05)
    ax.axis("off")
    ax.set_title(title, fontsize=10)
    plt.show()

def pc(name):
    """Pitch class (0-11) of a note name: C=0, C#=1, ... B=11.
    Args:
        name: a string like "C" or "F#"
    Returns:
        The pitch class (0-11) of the note.
    """
    return T(name + "4").midi % 12

print("Ready to go!")

# %% [markdown] id="HSvUZlirjSoD"
# # Part 1 What *is* a note?
#
# A pure tone has one frequency; a musical note has a perceived pitch.

# %% [markdown] id="6031814c"
# ## 1.1 Sound is vibration
#
# Pluck a guitar string. It swings back and forth, shoving the surrounding air. The air carries those pushes and pulls to your eardrum as a *pressure wave*. If you plotted the pressure over time, you'd see a wavy line.
#
# The most important property of that wave is **how fast it repeats**. We count *cycles per second*, a unit called **Hertz (Hz)**. A string that swings back and forth 440 times per second produces a wave with a *frequency* of 440 Hz.
#
# The simplest possible wave is a **sine wave**, a perfectly smooth back-and-forth. Let's draw three of them and then listen. Notice how the higher-frequency wave "squeezes" more cycles into the same amount of time.

# %% id="edd1b3ad" outputId="68a1efb2-4aad-4c3c-ed6d-36829a6fdb10"
t = np.linspace(0, 0.01, 2000)        # the first 10 milliseconds
fig, axes = plt.subplots(3, 1, figsize=(8, 4.5), sharex=True)
for ax, f in zip(axes, [220, 440, 880]):
    ax.plot(t * 1000, np.sin(2 * np.pi * f * t))
    ax.set_ylabel(f"{f} Hz"); ax.set_yticks([])
axes[-1].set_xlabel("time (milliseconds)")
fig.suptitle("Three pure tones: more cycles per second = higher pitch")
plt.tight_layout(); plt.show()

# %% [markdown] id="b304c95f"
# 🎧 **Listen.** Same wave shape, three speeds. Your brain reads "faster" as "higher."

# %% id="8a876692" outputId="bf779c04-3c0f-4f9e-fab7-850d7b8c3c0b"
for f in [220, 440, 880]:
    print(f"{f} Hz")
    hear(sine(f, 1.2))

# %% [markdown] id="f9b319a9"
# ## 1.2 A note has a pitch and a name
#
# Pitch is the perceived highness or lowness of a sound. A pure sine tone has one frequency; sounds from instruments are more complex. For now, use a single frequency as a simple model for pitch—we'll return to complex sounds in Part 2.
#
# Note names ("A", "C♯"...) are labels that let us talk about particular pitches. By a common modern convention, the A above middle C is tuned to **440 Hz**, and other pitches are described relative to it. Tuning standards can vary.
#
# PyTheory represents a note as a `Tone`. The `"A4"` notation means *"the note A, in octave 4."* (Octave numbers identify which A; `A4` is the one at 440 Hz under this tuning convention.)

# %% id="32a746e0" outputId="bf5c065e-c62a-48aa-e496-6f2211db8d0c"
A4 = T("A4")
C4 = T("C4")               # "middle C"
print("A4 frequency:", A4.pitch(), "Hz")
print("Middle C (C4):", round(C4.pitch(), 2), "Hz")

# We can go the other way too: what note is closest to 500 Hz?
print("500 Hz is closest to:", Tone.from_frequency(500).full_name)

# %% [markdown] id="5e8adaf7"
# Human hearing spans roughly **20 Hz to 20,000 Hz**; speaking voices live around 60–250 Hz; the top of a piano is about 4,186 Hz. Most music happens in the middle of that range.
#
# 🧪 **Try it:** Pick any frequency between 100 and 2000 and run the cell below. Which note is it closest to? Does it *sound* like that note?

# %% id="37b23e82" outputId="cacb2cf3-6a38-4093-ae3e-a457ee06a3af"
my_freq = 330    # <- change me
print(f"{my_freq} Hz is close to: {Tone.from_frequency(my_freq).full_name}")
hear(sine(my_freq, 1.5))

# %% [markdown] id="f0b02824"
# # Part 2 Why do notes repeat every octave?
#
# Play A, then the next A up. They sound like "the same note, higher." That's why they share a letter name. Let's look at their frequencies.

# %% colab={"base_uri": "https://localhost:8080/"} id="42aabc0f" outputId="cdce4791-56f0-4b5f-a744-7a3f1e270b03"
print(f"{'note':<5}{'frequency':>11}{'jump from previous':>22}{'ratio':>8}")
prev = None
for octave in range(1, 8):
    f = T(f"A{octave}").pitch()
    jump = "" if prev is None else f"+{f - prev:,.0f} Hz"
    ratio = "" if prev is None else f"x {f / prev:.0f}"
    print(f"A{octave:<4}{f:>9,.0f} Hz{jump:>20}{ratio:>8}")
    prev = f

# %% [markdown] id="735f23b0"
# ## 2.1 We hear *ratios*, not differences
#
# Look at the table. Each octave step **adds more Hz** than the last (+55, +110, +220, +440...), but your ear hears every step as the *same size*. What stays constant is the **ratio: every octave exactly doubles the frequency.**
#
# This is a deep fact about hearing: **perception of pitch is logarithmic.** Equal *ratios* sound like equal *distances*. Plotting on a log scale turns the exponential curve into a straight line, where every single octave step is spaced by an equal, uniform distance. This matches how we hear:

# %% colab={"base_uri": "https://localhost:8080/", "height": 399} id="b81e393f" outputId="03a4e10f-605c-45ef-bcc6-b47830b9ba5d"
octaves = list(range(1, 8))
freqs = [T(f"A{o}").pitch() for o in octaves]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.2))

ax1.plot(octaves, freqs, "o-")
ax1.set_title("Frequency in Hz\n(steep curve - not how we hear it)")

ax2.plot(octaves, np.log2(freqs), "o-", color="tab:green")
ax2.set_title("log2(frequency)\n(straight line = how we hear it)")

for ax in (ax1, ax2): ax.set_xlabel("octave number of A")

plt.tight_layout()
plt.show()

# %% [markdown] id="22023798"
# 🎧 Five A's, each double the last. Each step should feel like the *same* leap, even though the gaps in Hz keep growing.

# %% colab={"base_uri": "https://localhost:8080/", "height": 61} id="4c1d3e2b" outputId="16d2f8a2-ba32-4140-ec85-a4236ff4b8d3"
play_seq(["A2", "A3", "A4", "A5", "A6"], ms=800)

# %% [markdown] id="49bd3a15"
# ## 2.2 But why do octaves sound like "the same note"?
#
# A real instrument never plays just one frequency. Because a string is fixed at both ends, plucking or striking it sets up overlapping standing waves with stationary points (**nodes**) and peak-swing points (**antinodes**). The string vibrates as a whole (the **fundamental**) *and simultaneously* in halves, thirds, quarters… Each of these partial vibrations adds a quieter, higher pitch called an **overtone** (or **harmonic**). Since wave speed along the string is fixed (as the speed depends on the string's tension and linear mass density, which doesn't change), and $v = \lambda f$ ($\lambda$ is wavelength and $f$ is frequency), shorter vibrating segments mean shorter wavelengths ($\lambda/2$, $\lambda/3$, $\lambda/4$, …) and therefore faster cycles, turning halves and thirds into **$2f$** and **$3f$**. If the fundamental is `f`, the harmonics are `**f, 2f, 3f, 4f, 5f, …**`, a set of integer multiples called the **harmonic series**, whose relative strengths shape an instrument's **timbre** (tone color).
#
# The second harmonic helps explain why octaves are closely related: it is exactly twice the fundamental. This is an important part of the story, not a complete explanation of octave perception; hearing and musical context matter too.
#

# %%
L = 1.0  # normalized string length
x = np.linspace(0, L, 600)

modes = [
    (1, "1st harmonic (fundamental, f)", "λ₁ = 2L"),
    (2, "2nd harmonic (halves → 2f)", "λ₂ = L"),
    (3, "3rd harmonic (thirds → 3f)", "λ₃ = 2L/3"),
]

fig, axes = plt.subplots(len(modes), 1, figsize=(9, 4.8), sharex=True)

for ax, (n, label, wl_text) in zip(axes, modes):
    # Plot peak envelope (+sin and -sin) to show standing-wave oscillation
    y_pos = np.sin(n * np.pi * x / L)
    y_neg = -y_pos

    ax.axhline(0, color="#888888", lw=1.0, ls="--")
    ax.plot(x, y_pos, color="#1f77b4", lw=2.0)
    ax.plot(x, y_neg, color="#1f77b4", lw=1.2, alpha=0.45)

    # Nodes: x_k = k * L / n for k = 0..n
    node_x = np.linspace(0, L, n + 1)
    ax.scatter(node_x, np.zeros_like(node_x), color="#d62728", s=36, zorder=4)

    # Antinodes: midpoints between adjacent nodes
    anti_x = (node_x[:-1] + node_x[1:]) / 2
    anti_y = np.sin(n * np.pi * anti_x / L)
    ax.scatter(anti_x, anti_y, color="#2ca02c", s=30, zorder=4)

    ax.set_ylim(-1.45, 1.45)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title(f"{label}   |   {wl_text}", loc="left", fontsize=9.5, pad=4)

# Shared legend on the top subplot
axes[0].scatter([], [], color="#d62728", s=36, label="Node (0 motion)")
axes[0].scatter([], [], color="#2ca02c", s=30, label="Antinode (max swing)")
axes[0].legend(loc="upper right", frameon=True, fontsize=8)

axes[-1].set_xlabel("Position along string (x / L)")
axes[-1].set_xlim(0, L)
plt.tight_layout()
plt.show()

# %% [markdown]
# To recap:
#
# * **Pitch:** In many sounds, perceived pitch is associated with the fundamental frequency `f`; overtones mainly shape timbre.
# * **Timbre (tone color):** The *relative strengths* of `2f, 3f, 4f, ...` are why a violin, a piano, and a plucked guitar string playing the exact same note (say, A4 at `440 Hz`) sound unmistakably different, and why a pure `sine()` tone from our previous code snippet sounds so smooth and "hollow" by comparison (it has energy only at `f`, with zero overtones).
#
# Now come back to our question: why do octaves sound like "the same note"? Notice what the *second* harmonic is: `2f` — **exactly the octave above.** So when you play A3, the note A4 is already *inside* its sound. Your brain hears A4 as "contained in" A3 — a purer version of something already there. That's why we give them the same name.
#
# Just for curiosity, let's look at the harmonic series of a low C and see which notes live inside it. (We also measure how far each harmonic sits from the nearest named note, in **cents**. 100 cents = one semitone, the smallest step on a piano.)

# %% colab={"base_uri": "https://localhost:8080/"} id="e188a7b8" outputId="923e41d5-271f-4af6-c9dd-bc56e44a17ed"
C2 = T("C2")
print(f"{'harmonic':<10}{'freq (Hz)':>10}  {'nearest note':<13}{'off by (cents)':>15}")
for n, f in enumerate(C2.overtones(16), start=1):

    # Find the nearest named note to this frequency
    near = Tone.from_frequency(f)

    # Calculate the difference in cents between the harmonic frequency and the nearest note's frequency
    cents = 1200 * log2(f / near.pitch())

    print(f"{n:<10}{f:>10.1f}  {near.full_name:<13}{cents:>+15.0f}")

# %% [markdown]
# Read the "nearest note" column downward: **C, C, G, C, E, G, A#, C, D, E...** The first six harmonics spell the notes of a **C major chord** (C-E-G). Nature hands us the major chord for free. Hold that thought — we'll use it in Parts 3, 4, and 8.
#
# Also notice harmonics 7, 11, 13, 14 land *between* piano keys (large "off by" numbers). The piano can't play those exactly; we'll see why in Part 4.

# %% [markdown] id="QYKabHgkVZ_9"
# # Part 3 Why do some notes sound good together?
#
# Play two notes at once and sometimes they blend smoothly ("consonant"), sometimes they grind ("dissonant"). Is that just taste? Partly culture, but there's real physics underneath.

# %% [markdown] id="0abaa550"
# ## 3.1 Waves that line up vs. waves that clash
#
# When two sine waves play together, the air feels their **sum**. If their frequency ratio is a simple fraction (like 3:2), the combined wave repeats after a relatively short time. A more complex ratio (like the just-intonation tritone 45:32) takes longer to repeat. For frequencies `f₁` and `(p/q)f₁`, with `p/q` in lowest terms, the combined pattern repeats at `f₁ / q` Hz.
#
# Any rational ratio eventually repeats; the point here is that the repeat time differs. This is a useful way to compare periodicity, not a complete explanation of consonance. The pure-sine examples below have no overtones, so they illustrate the combined waveform rather than roughness between the harmonics of real instrument sounds. We'll listen and compare the ideas carefully.

# %% id="2b8150fc" outputId="0c1ed950-f6bd-409c-e568-f66c8579aa3a"
base = 200
candidates = {
    "octave (2:1)": Fraction(2, 1),
    "perfect fifth (3:2)": Fraction(3, 2),
    "perfect fourth (4:3)": Fraction(4, 3),
    "major third (5:4)": Fraction(5, 4),
    "minor third (6:5)": Fraction(6, 5),
    "tritone (45:32)": Fraction(45, 32),
}
print(f"{'interval':<24}{'top note':>9}{'combined wave repeats every':>30}")
for name, r in candidates.items():
    top = base * r
    repeat_hz = base / r.denominator
    print(f"{name:<24}{float(top):>7.1f} Hz{1000 / repeat_hz:>22.1f} ms")

# %% [markdown] id="466f4488"
# The simpler the ratio, the shorter the repeat time. Let's *see* it. Below, each panel shows the **sum** of two sine waves over 40 ms. Look for how soon the pattern starts over.

# %% id="79cdfda7" outputId="711e2fd8-7c83-43bb-ad1f-3845f424f977"
fig, axes = plt.subplots(4, 1, figsize=(9, 6.5), sharex=True)
t = np.linspace(0, 0.04, 4000)
for ax, (name, r) in zip(
    axes,
    [
        ("octave (2:1)", Fraction(2, 1)),
        ("perfect fifth (3:2)", Fraction(3, 2)),
        ("major third (5:4)", Fraction(5, 4)),
        ("tritone (45:32)", Fraction(45, 32)),
    ],
):
    wave = np.sin(2 * np.pi * base * t) + np.sin(2 * np.pi * base * float(r) * t)
    ax.plot(t * 1000, wave, lw=1)
    ax.set_ylabel(name, rotation=0, ha="right", va="center")
    ax.set_yticks([])
axes[-1].set_xlabel("time (ms)")
plt.tight_layout()
plt.show()

# %% [markdown] id="4442b054"
# The octave and fifth repeat within this window; the 45:32 tritone takes 160 ms to repeat, so its full pattern does not fit here.
#
# 🎧 **Now listen** to the pairs as pure sine waves. Many listeners hear the simple-ratio pairs as more settled, but this is not a universal ranking: register, timbre, musical context, and listening experience all affect the result. The sine-wave demo illustrates periodicity, not the full sound of an instrument.

# %% id="248a1715" outputId="06f0997d-98c3-4723-d2b4-d9ead69e9c56"
for name, r in candidates.items():
    print(name)
    hear(sine(base, 2.0, 0.2) + sine(base * float(r), 2.0, 0.2))

# %% [markdown] id="d0753d37"
# ## 3.2 The other ingredient: beating
#
# What happens when two frequencies are *almost* equal? They drift in and out of phase, so the combined sound swells and fades. These pulses are called **beats**, and their speed equals the *difference* in frequency. 440 Hz against 444 Hz gives 4 beats per second.
#
# Slow beats sound like a wobble. But when two notes are close enough that beats become fast (roughly 20–100 per second), the wobble blurs into **roughness**. Many theorists argue that *roughness between the harmonics of two notes* is the main physical source of dissonance. Notes with simple ratios have harmonics that line up exactly, so there's nothing to rub against.

# %% id="e6b77374" outputId="bc66fd03-9c2a-4038-b323-1881947ce4b2"
t = np.linspace(0, 1, 8000)
wave = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 444 * t)
plt.figure(figsize=(9, 2.6))
plt.plot(t, wave, lw=0.5)
plt.plot(t, 2 * np.cos(np.pi * 4 * t), "r--", lw=1, label="envelope (4 beats/second)")
plt.plot(t, -2 * np.cos(np.pi * 4 * t), "r--", lw=1)
plt.legend(loc="upper right")
plt.title("440 Hz + 444 Hz = a tone that swells 4 times per second")
plt.xlabel("seconds")
plt.show()
hear(sine(440, 3, 0.2) + sine(444, 3, 0.2))

# %% [markdown] id="060e45fc"
# ## 3.3 Letting PyTheory measure it
#
# PyTheory can estimate how well a chord's overtones line up (`harmony`) and how rough it is (`dissonance`, in the spirit of the Plomp–Levelt roughness model). First, `harmony` for every interval from unison up to the octave, starting from middle C:

# %% id="867b66e9" outputId="2d679131-5fa0-4928-8928-6bbd46d53d9a"
C4 = T("C4")
semis = list(range(1, 13))
harm = [Chord([C4, C4 + n]).harmony for n in semis]
labels = [C4.interval_to(C4 + n) for n in semis]

plt.figure(figsize=(9, 3.2))
plt.bar(semis, harm, color="tab:green")
plt.xticks(semis, labels, rotation=45, ha="right")
plt.ylabel("harmony score\n(higher = overtones align)")
plt.title("PyTheory's harmony score for intervals above middle C")
plt.tight_layout()
plt.show()

# %% [markdown] id="91708d77"
# The tall bars are the **octave (2:1), fifth (3:2) and fourth (4:3)**, exactly the simplest ratios from our table, and the tritone is the lowest. That matches the story we derived by hand. The thirds and sixths score low here because their ratios (5:4, 6:5, 5:3, 8:5) are a bit more complex, but they're still smoother than the seconds, sevenths and tritone in everyday listening: they are the interval of "sweet" harmony in Western music, just a step below the perfect intervals.
#
# PyTheory's `dissonance` score is a separate roughness estimate. We can at least confirm the two comparisons that matter most:

# %% id="5d95321c" outputId="ac8c010e-69b5-4c0c-9b71-64abdee48092"
E4, G4 = T("E4"), T("G4")
print("fifth is more harmonic than tritone? ", Chord([C4, G4]).harmony > Chord([C4, C4 + 6]).harmony)
print("octave is less dissonant than a third?", Chord([C4, C4 + 12]).dissonance < Chord([C4, E4]).dissonance)


# %% [markdown] id="96ee59d4"
# > **A note of caution:** these scores come from a *model*, and models simplify. Treat them as a rough lens, not a universal measure of how pleasant or tense a sound is. Compare them with your listening, while remembering that timbre, register, musical context, and culture all matter.
#
# > **Culture matters too.** The major third (5:4) was considered harsh in medieval Europe, yet today it's the heart of "happy" chords. The tritone was once nicknamed *diabolus in musica* ("the devil in music") but anchors blues and jazz. The physics gives a *tendency*; cultures choose how to use it.

# %% [markdown] id="gLoyqyVUVn45"
# # Part 4 · Why twelve notes? And why those names?
#
# So far we've found two special ratios, both from the harmonic series: the **octave (2:1)** and the **perfect fifth (3:2)** (harmonic 3 is a fifth above harmonic 2). Let's see what happens if we use the fifth as a *building tool*.

# %% [markdown] id="67b79395"
# ## 4.1 Stacking fifths
#
# Start on any note (with frequency `f`). Go up a fifth (multiply frequency by 3/2). Do it again. And again. Whenever we climb past an octave (i.e. above `2f`), we fold back down by dividing by 2 (octave equivalence from Part 2 says that's the "same" note). This is how **Pythagoras' school** built a scale ~2,500 years ago. We'll use exact fractions so there's no rounding.

# %% id="a5df3921" outputId="7c4fe3ca-dc64-4b47-c79f-ee3a73b6ed1c"
def cents(ratio):
    """Size of a frequency ratio in cents (1200 cents = one octave)."""
    return 1200 * log2(ratio)

ratio = Fraction(1, 1)
chain = []
for step in range(13):
    chain.append(ratio)
    ratio *= Fraction(3, 2)
    while ratio >= 2:            # fold back into one octave
        ratio /= 2

print(f"{'step':<6}{'ratio':>14}{'decimal':>10}{'cents above start':>20}")
for i, r in enumerate(chain):
    print(f"{i:<6}{r!s:>14}{float(r):>10.4f}{cents(r):>20.2f}")

# %% [markdown] id="f77f9e20"
# After **12** fifths we *almost* return to where we started (step 12 → ratio 531441/524288 ≈ 1.0136), but not quite: we overshoot by about **23.46 cents**. This leftover gap is the **Pythagorean comma**. Mathematically it's because powers of 3 and powers of 2 never exactly meet (3¹² ≠ 2¹⁹).
#
# Let's see the 12 folded fifths as dots on a circle that represents one octave. Each numbered dot is a fifth above the last, folded into the same octave. The angle of each dot represents the pitch within the octave. The green dot is the 0th step (the starting point). The red dot is the 12th step, which overshoots the starting point by the Pythagorean comma:

# %%
# Plot the 12 fifths as a circle in polar coordinates, where the angle is the pitch within the octave and 
# The green dot is the 0th step (the starting point). 
# The blue dot is the 1st step, and so on.
# The red dot is the 12th step, which overshoots the starting point by the Pythagorean comma.

# Calculate the angles and set the radii for the 12 fifths
angles = [2 * np.pi * cents(r) / 1200 for r in chain]
radii = np.ones(len(chain))  * 1.65

fig, ax = plt.subplots(figsize=(5.2, 5.2), subplot_kw={"projection": "polar"})
ax = cast(PolarAxes, ax)

# Reference line at 0 cents (12 o'clock) to show where the octave wraps
ax.plot([0, 0], [0, radii[0]], color="#999999", ls="--", lw=1.0, zorder=1)
ax.plot([angles[-1], angles[-1]], [0, radii[-1]], color="#999999", ls="--", lw=1.0, zorder=1)

# Draw a circle at radius 1.65 to represent the octave boundary
theta_circle = np.linspace(0, 2 * np.pi, 360)
r_circle = np.full_like(theta_circle, 1.65)
ax.plot(theta_circle, r_circle, color="#cccccc", lw=1.0, ls=":", zorder=1)

# Main spiral path
ax.plot(angles, radii, "-", color="#1f77b4", lw=1.6, zorder=2)
ax.scatter(angles[1:-1], radii[1:-1], color="#1f77b4", s=28, zorder=3)

# Emphasize start (0) and 12th fifth (12) to highlight the comma gap
ax.scatter([angles[0]], [radii[0]], color="#2ca02c", s=45, zorder=4)
ax.scatter([angles[-1]], [radii[-1]], color="#d62728", s=45, zorder=4)

for i, (a, r) in enumerate(zip(angles, radii)):
    ax.text(a, r + 0.1, str(i), ha="center", va="center", fontsize=9, zorder=5)

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_rmax(1.82)
ax.set_yticks([])
ax.set_xticks([])
ax.spines["polar"].set_visible(False)
# ax.spines["polar"].set_color('#CCCCCC')
ax.set_title(
    "12 just fifths folded into 1 octave: (12) misses (0) by ~23.46 cents\n(angle = pitch within the octave)",
    fontsize=9.5,
    pad=14,
)

plt.tight_layout()
plt.show()

comma_cents = cents(chain[12]) - 1200 * round(cents(chain[12]) / 1200)
print(f"Pythagorean comma: {comma_cents:.2f} cents")

# %% [markdown]
# We can also see the unfolded 12 fifths as a spiral that fails to close. The spiral is colored by the number of full turns it has made. Each color represents a different octave. The green dot is the 0th step (the starting point), the black dots are the next 1 to 11 steps, and the red dot is the 12th step, which overshoots the starting point by the Pythagorean comma.

# %%
total_turns = 12 * log2(1.5)  # ~7.01955 turns
max_theta = 2 * np.pi * total_turns
r_start, r_end = 0.5, 2.0

# Dense curve for the spiral itself
theta_curve = np.linspace(0, max_theta, 1400)
r_curve = np.linspace(r_start, r_end, len(theta_curve))

# Discrete fifth steps k = 0..12 along that same spiral
k_steps = np.arange(13)
frac = k_steps / 12.0
theta_steps = max_theta * frac
r_steps = r_start + frac * (r_end - r_start)

fig, ax = plt.subplots(figsize=(5.4, 5.4), subplot_kw={"projection": "polar"})
ax = cast(PolarAxes, ax)

# Color each 360-degree (2*pi) turn differently
n_full_turns = int(total_turns)
turn_boundaries = [k * 2 * np.pi for k in range(1, n_full_turns + 1)]
# Insert exact 2*pi*k points so consecutive turn segments meet seamlessly
theta_dense = np.unique(np.concatenate([theta_curve, turn_boundaries]))
r_dense = r_start + (theta_dense / max_theta) * (r_end - r_start)

colors = plt.cm.Paired(np.arange(n_full_turns + 1))

for turn_idx in range(n_full_turns + 1):
    t_start = turn_idx * 2 * np.pi
    t_end = min((turn_idx + 1) * 2 * np.pi, max_theta)
    mask = (theta_dense >= t_start) & (theta_dense <= t_end)
    ax.plot(
        theta_dense[mask],
        r_dense[mask],
        "-",
        color=colors[turn_idx],
        lw=1.8,
        zorder=2,
    )

# Discrete fifth markers (0..12)
ax.scatter(theta_steps, r_steps, color="#1f2937", s=30, zorder=4)
ax.scatter([theta_steps[0]], [r_steps[0]], color="#2ca02c", s=50, zorder=5)
ax.scatter([theta_steps[-1]], [r_steps[-1]], color="#d62728", s=50, zorder=5)

for i, (a, r) in enumerate(zip(theta_steps, r_steps)):
    if i in range(13):
        ax.text(a, r + 0.08, str(i), ha="center", va="center", fontsize=8.5, zorder=6)

ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_rmax(2.18)
ax.set_yticks([])
ax.set_xticks([])
ax.spines["polar"].set_visible(False)
ax.set_title(
    "Unfolded 12 fifths along a spiral\n(each 360° turn = 1 octave; ~7 turns + 23.46 cents)",
    fontsize=9.5,
    pad=14,
)

plt.tight_layout()
plt.show()

# %% [markdown] id="5af24726"
# 🎧 **Hear the comma.** Below, a note and the note you reach after 12 "folded" fifths (which "should" be the same). They differ by ~3.6 Hz, so you hear slow **beating** — exactly the wobble from Part 3.2.

# %% id="b7c56f79" outputId="3f14b3b0-37b2-49eb-c023-881813cff0f3"
f = T("C4").pitch()
hear(sine(f, 3, .2) + sine(f * float(chain[12]), 3, .2))
print(f"beat rate ≈ {f*float(chain[12]) - f:.1f} per second")

# %% [markdown] id="58e2e9da"
# So the stack of fifths gives us a **chain of 12 distinct notes** whose 13th is (nearly) a repeat of the first. This gives a mathematical motivation for the familiar Western set of 12 pitch names within an octave: it is where the 3:2 fifth and 2:1 octave nearly meet. It is not a claim that one calculation alone explains the full history of musical tuning.
#
# ## 4.2 Is 12 special? Let's test it
#
# Imagine dividing the octave into `n` equal steps. How closely can we approximate a pure 3:2 fifth (701.96 cents)? Below we scan n = 1…60 and print only new record-low errors, i.e., divisions that beat every smaller n before it:

# %% id="a6e88a29" outputId="412a52bc-6803-40fb-c613-e2bd21de452c"
fifth = cents(Fraction(3, 2))
best = 1e9
print(f"{'divisions':<11}{'closest fifth':>15}{'error (cents)':>16}")
for n in range(1, 61):
    steps = round(n * fifth / 1200)
    err = abs(steps * 1200 / n - fifth)
    if err < best:
        best = err
        print(f"{n:<11}{steps*1200/n:>13.1f}{err:>16.2f}")

# %% [markdown] id="2b4b2baf"
# 5 and 7 are decent for rough sketches (pentatonic and diatonic scales, which we'll meet in Part 6). **12 is the first division in this search that gets within 2 cents** of a pure fifth. The 2-cent cutoff is a practical benchmark, not a universal boundary of hearing. Later winners (29, 41, 53) are more accurate but require many more divisions per octave; 12 is a useful balance between accuracy and playability.
#
# (Other cultures chose differently: gamelan, Indian *shruti*, and Arabic *maqam* systems split the octave other ways. PyTheory ships many of them. See the [Musical Systems guide](https://pytheory.org/guide/systems.html) when you're ready.)
#
# ## 4.3 Equal temperament: sharing the error
#
# The stacked-fifth scale has a problem: that leftover comma lands in one place, making one fifth ("the wolf") sound terrible and meaning every key sounds different. The modern fix, **12-tone equal temperament (12-TET)**, shrinks every fifth by a tiny amount (the comma ÷ 12 ≈ 1.96 cents) so the circle closes perfectly.
#
# The result is elegantly simple: every semitone is the same ratio, **2^(1/12) ≈ 1.05946**. Twelve of them multiply to exactly 2, an octave.

# %% id="534f4e4c" outputId="3049e6ec-2921-4d8b-88d9-fe224562ff09"
semitone = 2 ** (1 / 12)
print("one semitone ratio:", round(semitone, 5), "   twelve of them:", round(semitone ** 12, 10))

# PyTheory's Tone does this arithmetic for us: `tone + n` moves up n semitones.
C4 = T("C4")
print(f"\n{'steps':<7}{'note':<6}{'frequency':>10}")
for n in range(13):
    t = C4 + n
    print(f"{n:<7}{t.name:<6}{t.pitch():>10.2f} Hz")

# %% [markdown] id="d4c27a58"
# How far did we bend the pure stacked fifths to get equal temperament? Compare the two, note by note (in cents):

# %% id="bdae6d1e" outputId="30d9224a-c9a6-4b11-8da7-d201b24ffe1b"
# Pythagorean notes, sorted within the octave, vs. equal temperament's 0,100,200,...
pyth = sorted(cents(r) for r in chain[:12])
equal = [100 * i for i in range(12)]
print(f"{'semitone':<10}{'Pythagorean':>12}{'12-TET':>9}{'difference':>12}")
for i, (p, e) in enumerate(zip(pyth, equal)):
    print(f"{i:<10}{p:>12.1f}{e:>9}{p - e:>+12.1f}")

# %% [markdown] id="25b6aa12"
# No note moves more than ~22 cents (about a fifth of a semitone). That's the price of being able to play in every key.
#
# ## 4.4 The note names
#
# Why do we have *seven* letters (A–G) plus sharps and flats? Look at our chain of fifths again, but this time with note names. Starting on **F**:

# %% id="f7975db2" outputId="4c1b4cc5-8545-410f-cc4f-5de3d62cd009"
F4 = T("F4")
chain_names = [t.name for t in F4.circle_of_fifths()]
print("Chain of fifths from F:", " → ".join(chain_names))
print("First 7  (the naturals / white keys):", chain_names[:7])
print("Last 5   (the sharps / black keys):  ", chain_names[7:])

# %% [markdown] id="5aa066fd"
# There it is:
#
# * The **first seven links** of the chain, **F C G D A E B**, are the *white keys* — the "natural" notes with plain letter names.
# * The **next five links** (F♯ C♯ G♯ D♯ A♯) are the *black keys*, named by *sharpening* a natural note (♯ = raise by one semitone). The same keys can also be named by flattening (♭ = lower by a semitone): the black key between C and D is **C♯ or D♭**. Two names for one pitch are called **enharmonic equivalents**.
#
# (Why seven letters? Historically the Greeks and medievals worked mostly with 7-note scales built from seven fifths, and the alphabet naming stuck. Hold that thought: in Part 6 we'll see that those 7 notes are exactly a *major scale*.)
#
# A **pitch class** is a note name considered without its octave (for example, all Cs belong to one pitch class). Here's the keyboard: white keys in yellow, black keys in orange; the labels show how the 12 pitch classes wrap around in this tuning system. The familiar white-key/black-key picture is specific to the piano and does not by itself explain the full history of note spelling.

# %% id="d396a7df" outputId="9efea58f-f8c0-48d6-fd91-76140f9ca83e"
naturals = {pc(n) for n in "CDEFGAB"}
keyboard(highlight=range(12), labels={i: str(i) for i in range(12)},
         title="The 12 pitch classes (0 = C). White keys = the first 7 links in the chain of fifths")
print("C#/Db enharmonic check:", T("C#4").name, "=", T("C#4").enharmonic)

# %% [markdown] id="b52a20c5"
# PyTheory can list the entire chromatic ("colored") scale — all 12 notes — for you:

# %% id="7568e2e1" outputId="ab266dc9-80c4-44ee-e4f3-aa3a34022a4a"
chromatic = TonedScale(tonic="C4")["chromatic"]
print([t.name for t in chromatic.tones])

# %% [markdown] id="yafXbqEUVtwF"
# > **Key idea of Part 4:** Stacking fifths gives a useful mathematical route to the 12 pitch classes used in Western 12-tone equal temperament. The chain of fifths helps explain familiar note names, scales, and keys, while other musical traditions use other tuning systems.

# %% [markdown] id="ecWUuSXcWH9X"
# # Part 5 · Intervals: the atoms of music
#
# An **interval** is the distance between two notes. Everything in music (melodies, chords, scales) is built from intervals.

# %% [markdown] id="sxhwgwmzWSUi"
# ## 5.1 Measuring distance: semitones
#
# The smallest step on a piano (adjacent keys, white or black) is the **semitone** (or *half step*). Two semitones make a **whole tone** (whole step). We can count any interval in semitones.

# %% [markdown] id="746fa505"
# ## 5.2 Naming distance: size and quality
#
# Musicians name intervals with **two** pieces of information:
#
# 1. **Size**: count the *letter names*, inclusively. C→E is "a 3rd" (C-D-**E** = 3 letters). C→G is a 5th. This is just how counting started in the days of staff notation.
# 2. **Quality**: the exact number of semitones, which decides whether it's *perfect, major, minor, augmented* or *diminished*.
#
# Why do we need quality? Because "a third" alone is ambiguous: C→E (4 semitones) and C→E♭ (3 semitones) are both thirds, but they sound very different — one is bright, one is dark. Let's tabulate all intervals above middle C. The *ratios* are the "pure" ones from the harmonic series and the *cents* compare them to equal temperament:

# %% id="d8c4db47" outputId="49b6f525-92da-4724-e5ba-0accad0cc7c2"
just = {0: Fraction(1,1), 1: Fraction(16,15), 2: Fraction(9,8), 3: Fraction(6,5), 4: Fraction(5,4),
        5: Fraction(4,3), 6: Fraction(45,32), 7: Fraction(3,2), 8: Fraction(8,5), 9: Fraction(5,3),
        10: Fraction(9,5), 11: Fraction(15,8), 12: Fraction(2,1)}
C4 = T("C4")
print(f"{'semitones':<10}{'name':<14}{'pure ratio':>11}{'pure cents':>12}{'12-TET cents':>14}")
for n in range(13):
    name = C4.interval_to(C4 + n) if n else "unison"
    print(f"{n:<10}{name:<14}{str(just[n]):>11}{cents(just[n]):>12.1f}{n*100:>14}")

# %% [markdown] id="0ac91ffd"
# Notice the pattern in the names:
#
# * **Perfect** intervals — unison, 4th, 5th, octave — correspond to the simplest ratios (1:1, 4:3, 3:2, 2:1). They're called "perfect" because they keep the same character whether you're in a major or minor context.
# * **Major / minor** intervals — 2nds, 3rds, 6ths, 7ths — come in two qualities that differ by one semitone. The *minor* one is the smaller. (Major 3rd = 4 semitones, minor 3rd = 3.)
# * **Augmented** = one semitone bigger than perfect/major; **diminished** = one semitone smaller than perfect/minor.
#
# PyTheory also has named constants for them, so you can write music in terms of intervals instead of raw numbers:

# %% id="f68f4226" outputId="80df4a66-ec53-4e61-c9c7-012e1ac6681f"
print("P5 =", Interval.PERFECT_FIFTH, "semitones;  M3 =", Interval.MAJOR_THIRD, ";  tritone =", Interval.TRITONE)

# Spelling matters in theory books: 6 semitones above C can be written F# (an
# augmented 4th: C D E F = 4 letters) or Gb (a diminished 5th: C D E F G = 5 letters).
# PyTheory reports the shared sound, calling both of these a "tritone":
print(T("C4").interval_to(T("F#4")), "|", T("C4").interval_to(T("Gb4")))
# Compound intervals (bigger than an octave) work too:
print(C4.interval_to(C4 + 14))

# %% [markdown] id="305cdd89"
# ## 5.3 Hear them
#
# 🎧 Each interval is played melodically (one note, then the other) and then harmonically (together). Try to associate each sound with a *feeling*, or with a song you know:
#
# | Interval | A tune that starts with it |
# |---|---|
# | minor 2nd | the *Jaws* theme (two ominous notes) |
# | perfect 4th | "Here Comes the Bride" |
# | tritone | *The Simpsons* theme |
# | perfect 5th | "Twinkle, Twinkle, Little Star" |
# | octave | "Somewhere Over the Rainbow" |

# %% id="fcfaa462" outputId="3cbca3a1-eb15-4657-c7d5-a16fb71132d1"
for n in [1, 3, 4, 5, 6, 7, 12]:
    name = C4.interval_to(C4 + n)
    print(f"{name}  ({n} semitones)")
    melodic = np.concatenate([render(C4, 600), render(C4 + n, 900)])
    harmonic = render(Chord([C4, C4 + n]), 1400)
    hear(np.concatenate([melodic, silence(.3), harmonic]))

# %% [markdown] id="980a53b4"
# ## 5.4 Inversion: flipping an interval
#
# Take an interval, move its lower note up an octave, and you get its **inversion**. Because an octave is 12 semitones, the two intervals always add up to 12 semitones (and their *sizes* to 9):
#
# * 3rd ↔ 6th, 2nd ↔ 7th, 4th ↔ 5th
# * major ↔ minor, perfect ↔ perfect, augmented ↔ diminished

# %% id="2f30bca4" outputId="b830e7ce-5593-4437-91e8-5e36bb3f1735"
for n in [3, 4, 5, 6, 7, 8, 9]:
    print(f"{C4.interval_to(C4+n):<12} ({n:>2} st)  ⇄  {C4.interval_to(C4+12-n):<12} ({12-n:>2} st)")

# %% [markdown] id="kCVtUxdUZIpN"
# Notice the tritone (6) inverts to *itself* — it splits the octave exactly in half. That symmetry contributes to its characteristic tension in some tonal settings; what it seems to "lean" toward depends on the surrounding harmony.
#
# > **Key idea of Part 5:** An interval is a *ratio* of frequencies; we label it with a size (letter count) and a quality (semitone count). Simple ratios often support consonant sounds, but perceived consonance also depends on timbre, register, musical context, and culture.

# %% [markdown] id="548d629f"
# # Part 6 · Scales: choosing seven of the twelve
#
# Playing all 12 notes in any order sounds directionless. Many musical traditions use a **subset** of notes — a **scale** — which gives the music a *home* and a *flavor*. The most common Western scale has 7 notes. But which 7? The previous parts hand us the answer.

# %% [markdown] id="ElPbPVbFZRXZ"
# ## 6.1 The major scale falls out of the chain of fifths
#
# Take **seven consecutive links** of the chain of fifths (the same F C G D A E B we found in 4.4), then sort them by pitch within an octave:

# %% id="41bf966b" outputId="1f337677-0f1f-45d9-e4f4-b3a29d80e60a"
seven = [t.name for t in T("F4").circle_of_fifths()][:7]
print("7 links of the chain :", seven)

pcs = sorted(pc(n) for n in seven)
print("sorted by pitch      :", sorted(seven, key=pc))
steps = [(pcs[(i + 1) % 7] - pcs[i]) % 12 for i in range(7)]
print("semitone gaps between neighbours:", steps)
keyboard(highlight=pcs, root=0, title="7 consecutive fifths → the C major scale (red = tonic/home)")

# %% [markdown] id="769e6d6c"
# The gaps are **2, 2, 1, 2, 2, 2, 1** semitones, i.e. **whole, whole, half, whole, whole, whole, half**: the famous major-scale recipe, which now isn't arbitrary: *it's the shape you get from seven stacked fifths.* No wonder every note in it is only a short hop (on the chain) from the others, and the scale sounds coherent.
#
# Stop after **five** fifths (`C–G–D–A–E`) instead of seven, and you get the **pentatonic scale** (`C–D–E–G–A`) with gaps of `2-2-3-2-3` semitones. With no half steps anywhere in the scale, neighboring notes never rub a semitone apart—one reason pentatonic melodies often feel smooth to many listeners.
#
# PyTheory builds scales for us. `TonedScale(tonic=...)` gives access to named scales from any starting note:

# %% id="c3d36c8c" outputId="c8d73ca2-a524-4ccf-fd2b-34f8b4bb2f5d"
c_major = TonedScale(tonic="C4")["major"]
print("C major :", c_major.note_names)

def step_pattern(scale):
    m = [t.midi for t in scale.tones]
    return ["W" if b - a == 2 else "H" if b - a == 1 else str(b - a) for a, b in zip(m, m[1:])]

for tonic in ["C4", "G4", "D4", "Bb3"]:
    sc = TonedScale(tonic=tonic)["major"]
    print(f"{tonic:>4} major: {sc.note_names}  pattern {''.join(step_pattern(sc))}")

# %% [markdown] id="bf5e7c0e"
# Different starting note, different notes, **identical pattern.** The pattern *is* the scale; the starting note (the **tonic**, or "home" note) just decides where it sits.
#
# 🎧 Play the scale up and down, then the pentatonic.

# %% id="b4112127" outputId="abbd93c3-cf01-4bef-f199-d3767d63444c"
up = [t for t in c_major.tones]
play_seq(up + up[-2::-1], ms=420, gap=0)
print("pentatonic C D E G A:")
play_seq(["C4", "D4", "E4", "G4", "A4", "C5"], ms=480, gap=0)

# %% [markdown] id="33ff2a91"
# ## 6.2 Why unequal steps? The "home" test
#
# Why not a scale with all-equal steps? Run this experiment. First, the major scale **stopped one note early**. Notice the almost physical urge to finish on the high C:

# %% id="b0da5ee4" outputId="0283a891-36ee-4aa7-d76a-b41bca4c542f"
print("C D E F G A B ... (stops)")
play_seq(["C4", "D4", "E4", "F4", "G4", "A4", "B4"], ms=420, gap=0)

# %% [markdown] id="e5b2f8f2"
# That tension is **B → C: a half step**. In the major scale, the half steps at E–F and B–C help distinguish the scale degrees. B is called the **leading tone** because, in much Western tonal music, its position a semitone below C often creates a pull toward home. A whole-tone scale has no half-step leading tone; it can still have a tonal center, but that center is established in other ways:

# %% id="a342f604" outputId="7da63fd9-6794-490c-c284-489946a9a3af"
print("Whole-tone scale (all steps equal): no leading-tone half step")
play_seq(["C4", "D4", "E4", "F#4", "G#4", "A#4", "C5"], ms=480, gap=0)

# %% [markdown] id="1f84800c"
# Each scale position has a name (and PyTheory knows them). These **degrees** describe each note's role relative to home:

# %% id="8df9a9be" outputId="9c3efb22-5a76-4b9d-ce77-668059de9f2c"
for i in range(7):
    print(f"degree {i+1}: {c_major.degree_name(i):<12} → {c_major.note_names[i]:<3} (solfège: {c_major.tones[i].solfege})")

# %% [markdown] id="4803d325"
# ## 6.3 Major vs. minor
#
# Same recipe, but start the pattern in a different place, or alter some notes, and the mood changes. The **natural minor** scale is:

# %% id="145441a9" outputId="7111dabd-fb12-46bc-b94e-9cab0b6d3d84"
c_minor = TonedScale(tonic="C4")["minor"]
semis_major = [t.midi - c_major.tones[0].midi for t in c_major.tones]
semis_minor = [t.midi - c_minor.tones[0].midi for t in c_minor.tones]
print("C major notes:", c_major.note_names, " semitones from C:", semis_major)
print("C minor notes:", c_minor.note_names, " semitones from C:", semis_minor)

# %% [markdown] id="684abd85"
# The crucial difference is the **third degree**: 4 semitones (major 3rd, ratio 5:4) in major vs 3 (minor 3rd, 6:5) in minor. The 6th and 7th also drop one semitone. The lowered third is the main cue behind the common "bright"/"dark" contrast; the lowered sixth and seventh also affect the scale's color. These are useful listening descriptions, not universal emotional rules.
#
# 🎧 Same tonic (C), different third:

# %% id="c530639e" outputId="e09eb816-196b-4ca8-cdaa-780a14e7a3fe"
print("C major"); play_seq(c_major.tones, ms=380, gap=0)
print("C minor"); play_seq(c_minor.tones, ms=380, gap=0)

# %% [markdown] id="420673e0"
# Interesting: **C minor** has three flats (E♭, A♭, B♭), the same notes as **E♭ major**. And **A minor** uses exactly the *white keys*, the same notes as C major. Each major scale has a **relative minor** that shares all its notes but treats the 6th degree as home. This is the idea behind *modes*:
#
# ## 6.4 Modes: same notes, different home
#
# Play only the white keys, but start on each one in turn. You get 7 different scales, called **modes**. Same notes, different tonic → different interval pattern → different color.

# %% id="58a63b91" outputId="636ed82b-7f21-4b3c-a9de-7297b6a7f996"
mode_names = ["ionian", "dorian", "phrygian", "lydian", "mixolydian", "aeolian", "locrian"]
white = ["C", "D", "E", "F", "G", "A", "B"]
print(f"{'start':<6}{'mode':<13}{'notes':<26}{'pattern':<16}{'3rd'}")
for start, mode in zip(white, mode_names):
    sc = TonedScale(tonic=f"{start}4")[mode]
    third = (sc.tones[2].midi - sc.tones[0].midi)
    print(f"{start:<6}{mode:<13}{' '.join(sc.note_names[:7]):<26}{''.join(step_pattern(sc)):<16}{'major' if third == 4 else 'minor'}")

# %% [markdown] id="b2d37f3c"
# * **Ionian** = the major scale. **Aeolian** = the natural minor scale.
# * Modes with a *major* 3rd (Ionian, Lydian, Mixolydian) are often described as brighter; those with a *minor* 3rd (Dorian, Phrygian, Aeolian, Locrian) are often described as darker. These associations depend on musical context and familiarity.
# * Lydian's raised 4th and Locrian's diminished 5th give them distinctive sounds; whether a mode feels settled depends on how the music establishes its home.
#
# 🎧 All seven, in order. Notice how the *same notes* feel different:

# %% id="2f2d5267" outputId="b74497b2-5709-42d9-cd73-f3c8789d1bf4"
for start, mode in zip(white, mode_names):
    print(mode)
    sc = TonedScale(tonic=f"{start}4")[mode]
    play_seq(sc.tones, ms=330, gap=0)

# %% [markdown] id="dd8080a9"
# ## 6.5 A leading tone for minor: the harmonic minor scale
#
# In natural minor, the 7th degree is a whole step from home, so it does not create the same half-step leading tone. In tonal minor music, composers often raise the 7th by a semitone to strengthen the pull to the tonic; this note pattern is called **harmonic minor**. Minor melodies may vary the 6th and 7th degrees rather than using one fixed scale throughout. In some classical contexts, the ascending melodic-minor form raises both; descending lines often return to natural minor. Compare:

# %% id="555e033c" outputId="709e4bad-e260-4139-d05c-6fce183a26a9"
a_nat = TonedScale(tonic="A4")["minor"]
a_har = TonedScale(tonic="A4")["harmonic minor"]
print("A natural minor :", a_nat.note_names, "".join(step_pattern(a_nat)))
print("A harmonic minor:", a_har.note_names, "".join(step_pattern(a_har)))
play_seq(a_nat.tones, ms=380, gap=0)
play_seq(a_har.tones, ms=380, gap=0)

# %% [markdown] id="nOy8t3v4Zn7y"
# The G → G♯ raises the pull back to A, but creates an exotic three-semitone gap (F → G♯). That "augmented second" is the signature sound of harmonic minor.
#
# > **Key idea of Part 6:** A scale is a pattern of steps. The major scale is seven links of the chain of fifths. Its uneven steps give each note a unique role, with a "home" and notes that lean toward it. Modes are the same notes with a different home.

# %% [markdown] id="BMPEdzGzZwzp"
# # Part 7 · Keys and the circle of fifths
#
# A **key** identifies a tonal home and the collection of notes and harmonies organized around it. As a first approximation, "G major" means *G is home and the G-major scale is the main note collection*. A **key signature** is the shorthand that lists which notes are normally sharp or flat in that key; music can still use other notes as well.

# %% [markdown] id="d6a956a4"
# ## 7.1 The circle of fifths, finally explained
#
# If a major scale is seven consecutive links of the chain of fifths, then **moving to a different key = sliding the 7-link window along the chain by one**. Look at what happens (the window's tonic is its second note):

# %% id="80724162" outputId="9c97a32f-2e3f-4cee-bf86-4662c6d32b1a"
long_chain = [t.name for t in T("F4").circle_of_fifths()]
long_chain += ["E#", "B#"]            # continue the chain (sharp side)
for start in range(0, 7):
    window = long_chain[start:start + 7]
    print(f"window {start}: {' '.join(f'{n:<3}' for n in window)}   →  key of {window[1]} major")

# %% [markdown] id="fcab1ebe"
# Every slide **drops one note from the left** (a flat-side note) and **adds one new note on the right** (a sharper one). Result: each step clockwise adds exactly **one sharp**.
#
# * C major: no sharps → G major: F♯ → D major: F♯ C♯ → ...
# * Each new sharp appears in the order **F C G D A E B**, which is just the chain itself. That's the "Father Charles Goes Down And Ends Battle" mnemonic: nobody invented an order, it falls out of the fifths.
# * Sliding the window the *other* way adds flats, in the reverse order **B E A D G C F**.
#
# PyTheory's `Key` class knows all of this:

# %% id="cfe9f52c" outputId="4d4b1818-3710-43c3-c01e-34581ca1315b"
order = ["C", "G", "D", "A", "E", "B", "F#", "Db", "Ab", "Eb", "Bb", "F"]
print(f"{'key':<5}{'accidentals'}")
for k in order:
    sig = Key(k, "major").signature
    acc = " ".join(sig["accidentals"]) or "none"
    print(f"{k:<5}{acc}")

# %% [markdown] id="c7c9caef"
# Plot it as the familiar **circle**: major keys on the outside, their relative minors inside, and the number of sharps (♯) or flats (♭) beneath each.

# %% id="5e905b04" outputId="cbe1346b-aa41-42b1-ca9d-8e469e697666"
fig = plt.figure(figsize=(6.2, 6.2))
ax = fig.add_subplot(111, projection="polar")
ax = cast(PolarAxes, ax)
for i, k in enumerate(order):
    ang = 2 * np.pi * i / 12
    key = Key(k, "major")
    sig = key.signature
    count = (
        f"{sig['sharps']}♯"
        if sig["sharps"]
        else (f"{sig['flats']}♭" if sig["flats"] else "")
    )
    rel = str(key.relative).replace(" minor", "m")
    ax.text(ang, 1.0, k, ha="center", va="center", fontsize=16, weight="bold")
    ax.text(ang, 0.72, rel, ha="center", va="center", fontsize=11, color="tab:blue")
    ax.text(ang, 1.25, count, ha="center", va="center", fontsize=9, color="gray")
ax.set_ylim(0, 1.4)
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_xticks([])
ax.set_yticks([])
ax.spines["polar"].set_visible(False)
ax.set_title("Circle of fifths", pad=18)
plt.show()

# %% [markdown] id="7cf4a6d6"
# Going **clockwise** = up a fifth = add a sharp. **Counter-clockwise** = up a *fourth* = add a flat. Keys that are neighbours on the circle share 6 of their 7 notes, so they sound closely related, which is why songs often modulate to a neighbour.
#
# 🧪 Try different keys with the `Key` class:

# %% id="5c4972d0" outputId="7ef5a44d-9862-491b-b85e-597e15ff77e6"
k = Key("G", "major")
print("Notes:", k.note_names)
print("Signature:", k.signature)
print("Relative minor:", k.relative, "| Parallel minor:", k.parallel)

# %% [markdown] id="e9kM8gTRZ23p"
# # Part 8 · Chords: where they come from
#
# A **chord** is three or more notes sounding together. Why are chords built the way they are?

# %% [markdown] id="6f553d66"
# ## 8.1 Why stack *thirds*?
#
# Remember the harmonic series from Part 2.2? Harmonics 4, 5, 6 are **C, E, G**, in frequency ratio **4 : 5 : 6**. That's a major third (5:4) with a minor third (6:5) on top. Nature built a chord into every note. Chords by *stacking thirds* imitate this: the notes share a "family resemblance" because they're related by simple ratios.

# %% id="2c8b3b00" outputId="bd178846-bac2-4df0-e798-787fa284b3b5"
f = T("C4").pitch()
print("C E G in the pure ratio 4:5:6 ->", [round(f * k / 4, 1) for k in (4, 5, 6)], "Hz")
print("C E G in the 12-TET versions ->", [round((T("C4") + n).pitch(), 1) for n in (0, 4, 7)], "Hz")
play_together(["C4", "E4", "G4"], 2200)

# %% [markdown] id="9e3e7ee2"
# ## 8.2 Build triads from a scale
#
# A **triad** is three notes: a root, the note a third above, and the note a third above that. Using only the notes of a scale, "a third above" means **skip one scale note**. From C major (C D E F G A B), starting on C: take C, skip D, take E, skip F, take G → **C E G**. Start on D: **D F A**. Let's do this for every degree and measure the stacked thirds:

# %% id="2492cf16" outputId="36bc277f-12bb-473e-ced5-ffa937f237be"
names7 = c_major.note_names[:7]
midis7 = [t.midi % 12 for t in c_major.tones[:7]]
quality_of = {
    (4, 3): "major",
    (3, 4): "minor",
    (3, 3): "diminished",
    (4, 4): "augmented",
}
romans = ["I", "II", "III", "IV", "V", "VI", "VII"]

print(f"{'deg':<5}{'notes':<12}{'third+third':<13}{'quality':<12}{'PyTheory says'}")
for i in range(7):
    r, th, fi = midis7[i], midis7[(i + 2) % 7], midis7[(i + 4) % 7]
    stack = ((th - r) % 12, (fi - th) % 12)
    q = quality_of[stack]
    notes = f"{names7[i]} {names7[(i + 2) % 7]} {names7[(i + 4) % 7]}"
    print(
        f"{romans[i]:<5}{notes:<12}{str(stack):<13}{q:<12}{c_major.triad(i).identify()}"
    )

# %% [markdown] id="917df72c"
# Four chord qualities exist, depending on how the two thirds are sized:
#
# | Quality | Stack | Sound | Example |
# |---|---|---|---|
# | **Major** | major 3rd + minor 3rd (4+3) | bright, stable | C–E–G |
# | **Minor** | minor 3rd + major 3rd (3+4) | dark, stable | C–E♭–G |
# | **Diminished** | minor + minor (3+3) | tense, unstable | B–D–F |
# | **Augmented** | major + major (4+4) | dreamy, restless | C–E–G♯ |
#
# And a major scale always produces the same sequence of qualities. By convention we use **capital Roman numerals for major chords and lowercase for minor**, so the pattern reads:
#
# > **I ii iii IV V vi vii°**
#
# Notice what's *missing*: no augmented chord appears. In a major scale, the two stacked thirds can never both be major. (Try this with the harmonic minor scale and one *does* appear, on the 3rd degree. That's its "exotic" colour.)
#
# 🎧 Hear the four qualities on the same root:

# %% id="3462803c" outputId="5a256ac2-4572-49c6-feff-260ff6cc83c5"
for name in ["C", "Cm", "Cdim", "Caug"]:
    ch = Chord.from_name(name)
    print(f"{name:<5} → {ch.identify():<20} notes: {[t.name for t in ch.tones]}")
    play_together(ch.tones, 1600)

# %% [markdown] id="d5aa3ed6"
# ## 8.3 Chord names, inversions, and seventh chords
#
# `Chord.from_name("Am")` builds a chord from its symbol, and `.identify()` goes the other way, naming any set of notes you give it:

# %% id="fa4c650e" outputId="10da6f14-ab93-44f0-a383-1fea3e91efc9"
mystery = Chord([T("E4"), T("G4"), T("C5")])
print("Notes E-G-C are:", mystery.identify())  # same notes as C major, different order

# %% [markdown] id="e412a196"
# That chord has the notes C, E, G but **E is on the bottom**. This is called an **inversion**: the same chord with a different note in the bass. Inversions let you reshuffle a chord to make movement between chords smoother (see Part 9).

# %% id="48019454" outputId="2db15390-f1e6-4aeb-e930-11be23a391eb"
c = Chord.from_name("C")
for k, label in enumerate(["root position", "1st inversion", "2nd inversion"]):
    inv = c.inversion(k) if k else c
    print(f"{label:<14}: {[t.full_name for t in inv.tones]}  → still {inv.identify()}")
play_seq([c, c.inversion(1), c.inversion(2)], ms=1000)

# %% [markdown] id="6ea824fb"
# Add one more third on top of a triad and you get a **seventh chord** (four notes, e.g. C–E–G–B). Let's stack a 4th note for every degree of the major scale:

# %% id="78735712" outputId="5bdf2930-2854-4767-ba44-39ed77aac9b5"
for i in range(7):
    print(f"{romans[i]:<4}{c_major.seventh(i).identify()}")

# %% [markdown] id="bdZ6fYkpZ7kS"
# Look at the result: **only the chord on the 5th degree is a "dominant 7th"** (a major triad plus a minor 7th: G–B–D–F). That uniqueness is going to matter a lot in Part 9: *the key can identify its own home from that one chord.*
#
# > **Key idea of Part 8:** Chords are stacks of thirds, echoing the 4:5:6 of the harmonic series. The qualities come from how big the thirds are, and a major scale produces the fixed pattern I ii iii IV V vi vii°.

# %% [markdown] id="OegpvkpjaAKW"
# # Part 9 · Harmony: tension and release
#
# Music is a conversation of *tension* and *release*. Chords supply much of it. Let's see why some chords "want" to go to others.

# %% [markdown] id="fb107980"
# ## 9.1 Three families: tonic, subdominant, dominant
#
# Let's count how many notes each C-major triad shares with the home chord, **I (C–E–G)**. Sharing common tones creates a sense of continuity with home, though, as we'll see, pull and function depend on more than shared notes alone:

# %% id="e1918147" outputId="c610604e-a195-45f7-8ad7-2c305e9701f3"
tonic_notes = {"C", "E", "G"}
for i in range(7):
    ch = c_major.triad(i)
    nm = [t.name for t in ch.tones]
    shared = len(tonic_notes & set(nm))
    print(f"{romans[i]:<4}{ch.identify():<16}{' '.join(nm):<10} shares {shared} note(s) with I  {'█' * shared}")

# %% [markdown] id="b3cd9c79"
# Traditional harmony sorts the seven chords into three **functions**:
#
# * **Tonic (T)** — home, rest: **I**, plus vi and iii (which share two notes with I and so can substitute for it).
# * **Subdominant (S)** — departure, motion away from home: **IV** and **ii**.
# * **Dominant (D)** — maximum tension, *wants* to go home: **V** and **vii°**.
#
# PyTheory has this classification built in:

# %% id="609f4671" outputId="f138930c-947e-4acc-b8ea-b064abdec5d1"
k = Key("C", "major")
for func, chords in k.chords_by_function().items():
    print(f"{func:<12}{[c.identify() for c in chords]}")

# %% [markdown] id="e2830f12"
# The most fundamental musical sentence is **T → S → D → T**: leave home, wander, build tension, return. The classic **I – IV – V – I** is exactly that.
#
# ## 9.2 Why does V pull so hard toward I?
#
# Look at the notes of **V (G–B–D)** relative to home **C**:
#
# * **B** is a *half step* below C — the leading tone from Part 6.2, pulling up to C.
# * **D** is a whole step above C and sits next to E: it can fall to C or move up to E.
# * **G** is the *fifth* of the tonic chord — it can stay put, since G is in both chords!
#
# Now add the 7th to get **V7 (G–B–D–F)**. The new note **F** sits a half step above **E** (a note of the tonic chord), so it wants to fall to E. And B–F is a **tritone**, the unstable interval from Part 5. When B moves up to C and F moves down to E, the tritone *resolves inward* to a major third. Let's measure the "tension" PyTheory assigns:

# %% id="b1cc42a1" outputId="eb1ae039-43a0-4c35-aa41-c4d86c531b27"
for sym in ["C", "Am", "F", "G", "G7", "Bdim", "Cdim"]:
    ch = Chord.from_symbol(sym)
    t = ch.tension
    print(f"{ch.identify():<20}tension={t['score']:<5} tritones={t['tritones']}  dominant-function={t['has_dominant_function']}")

# %% [markdown] id="410d2cd5"
# In this selected comparison, the home chord has zero tension and **G7 scores highest**. These are PyTheory model scores, not a universal scale of musical tension. 🎧 Now hear the pull. First V7 alone (feel it hanging), then resolved to I:

# %% colab={"base_uri": "https://localhost:8080/", "height": 140} id="76baf240" outputId="78dd26ea-e7a5-4851-d421-6dca5707f70b"
g7, c_maj = Chord.from_name("G7"), Chord.from_name("C")
print("V7 … (unresolved)");   hear(render(g7, 1600))
print("V7 → I (resolved)");   hear(np.concatenate([render(g7, 1100), render(c_maj, 1800)]))

# %% [markdown] id="5bfe854d"
# ## 9.3 Smooth motion: voice leading
#
# Think of each note of a chord as a "voice" in a choir. Good chord changes move each voice as little as possible. `voice_leading` finds the smoothest connection between two chords, listing each voice's start, destination and the semitones travelled:

# %% id="4f8059c2" outputId="a34efb1d-1d96-4dbf-bfa2-d368d7bd704f"
for a, b, semis in Chord.from_name("C").voice_leading(Chord.from_name("G")):
    print(f"{a.name:>2} → {b.name:<2}  ({semis:+d} semitones)")

# %% [markdown]
# Note that this implementation pairs voices in upward/sorted order (`+4, +3, +2`), whereas an octave-wrapped minimum-distance version would let voices step down too (`G→G: 0`, `E→D: -2`, `C→B: -1`).

# %% [markdown] id="94666815"
# ## 9.4 Cadences: musical punctuation
#
# A **cadence** is the chord pair that ends a phrase, like punctuation. `detect_cadence(chord1, chord2, key)` names the gesture:

# %% id="3ba0ea37" outputId="0b0c6526-bd46-4183-df17-9887ca9e96e1"
pairs = [("G", "C", "authentic: V → I, the full stop"),
         ("F", "C", "plagal: IV → I, the 'Amen'"),
         ("Dm", "G", "half: ends on V, a comma / question"),
         ("G", "Am", "deceptive: V → vi, the surprise")]
for a, b, desc in pairs:
    ca, cb = Chord.from_name(a), Chord.from_name(b)
    print(f"{a:>2} → {b:<2} detected as {detect_cadence(ca, cb, 'C')!r:<24} ({desc})")
    play_seq([ca, cb], ms=1200, gap=0.1)

# %% [markdown] id="1b5ec5a6"
# **Why "imperfect authentic" for G → C?** A *perfect* authentic cadence needs both chords in root position (root in the bass) **and** the tonic note (C) on top, the highest voice. Our plain `G → C` voicing puts the 5th of the chord (G) on top, which is softer, so it counts as *imperfect*. Voice the final chord with C on top and the detector agrees:

# %% id="a185d806" outputId="2a7bc665-f899-48ce-8e95-69d7edbf502a"
tonic_on_top = Chord.from_midi_message(48, 52, 55, 60)       # C3 E3 G3 C4: C is the top note
print(detect_cadence(Chord.from_name("G"), tonic_on_top, "C"))

# %% [markdown] id="6703e315"
# Notice how the **half cadence** feels unfinished and the **deceptive cadence** swerves away from where you expect to land. Composers use these two to prolong or surprise.
#
# ## 9.5 Progressions
#
# A **chord progression** is a sequence of chords. Because of function, many progressions work across thousands of songs. Roman numerals are key-independent, so the same progression works in any key. PyTheory's `Key.progression` turns numerals into chords:

# %% id="68ba7527" outputId="cbf2fefb-7d71-491b-9cb7-467ac717f866"
key = Key("C", "major")
prog = key.progression("I", "V", "vi", "IV")
print("In C:", [c.identify() for c in prog])
print("In G:", [c.identify() for c in Key("G", "major").progression("I", "V", "vi", "IV")])
print("Back to numerals:", analyze_progression(prog, "C"))
play_seq(prog + prog[:1], ms=1500, gap=0.05)

# %% [markdown] id="a3035cd6"
# That's I–V–vi–IV: the engine behind hundreds of pop songs. Compare with the rock-and-roll skeleton **I–IV–V–I** (T → S → D → T):

# %% id="fc1300f0" outputId="a99205b3-8d71-445a-c4f0-261e61268c55"
p2 = key.progression("I", "IV", "V", "I")
print([c.identify() for c in p2], analyze_progression(p2, "C"))
play_seq(p2, ms=1400, gap=0.05)

# %% [markdown] id="ORVSRHkoaFNw"
# 🧪 **Try it:** Change `key`'s tonic to `"A"`, and use minor numerals like `Key("A","minor").progression("i","iv","V","i")`.
#
# > **Key idea of Part 9:** Chords have *functions*. Tension comes from leading tones and tritones; resolution moves them by small steps to a stable chord.

# %% [markdown] id="jGzSGJ5sapcS"
# # Part 10 · Rhythm and meter
#
# Pitch is only half of music; the other half is **time**.
#
# * **Beat** — the steady pulse you tap your foot to.
# * **Tempo** — how fast the beats go, in **beats per minute (BPM)**.
# * **Meter** — how beats are grouped into repeating patterns of strong and weak (a *measure* or *bar*).
#
# At 120 BPM, one beat lasts `60,000 / 120 = 500` milliseconds.

# %% [markdown] id="1ed52737"
# ## 10.1 Note durations
#
# Everything is measured relative to the **quarter note = 1 beat**. PyTheory's `Duration` stores them in beats:

# %% id="1b8ba5cc" outputId="24fa35c7-7ff3-4ad4-e2bc-85799c2df166"
bpm = 120
ms_per_beat = 60000 / bpm
print(f"At {bpm} BPM one beat = {ms_per_beat:.0f} ms\n")
print(f"{'duration':<20}{'beats':>7}{'milliseconds':>14}")
for d in [Duration.WHOLE, Duration.HALF, Duration.DOTTED_QUARTER, Duration.QUARTER,
          Duration.EIGHTH, Duration.TRIPLET_QUARTER, Duration.SIXTEENTH]:
    print(f"{d.name:<20}{d.value:>7.2f}{d.value * ms_per_beat:>14.0f}")


# %% [markdown] id="8f4ea097"
# A **dotted** note is 1.5× as long (the dot adds half again). A **triplet** squeezes 3 notes into the space of 2, so a "triplet quarter" is 2/3 of a beat.
#
# ## 10.2 Meter and time signatures
#
# A time signature has two numbers. The **top** gives the number of notated units in a bar, and the **bottom** names the note value for each unit (4 = quarter note, 8 = eighth note). In simple meters such as 3/4, the top number also gives the beats. In compound meters such as 6/8, the eighth notes are usually grouped into two larger beats, each divided into three. Meter is about **how those units are grouped and accented**, not which notes you play; the first beat of a bar is usually strongest.
#
# Let's build a click track from scratch, accent included, so we can *hear* meters. The patterns below group the bottom-number units; each group corresponds to a beat or beat subdivision as described:

# %% id="6c4aab18" outputId="e0759f33-733a-4eb4-9542-a8342a9e858f"
def click_bar(groups, unit_s=0.25, cycles=2):
    """Click track. `groups` = size of each beat group (in pulses). First pulse = loudest."""
    out = []
    for _ in range(cycles):
        for g_i, g in enumerate(groups):
            for p in range(g):
                amp = 0.9 if (g_i == 0 and p == 0) else 0.55 if p == 0 else 0.2
                freq = 1500 if amp == 0.9 else 1000 if amp == 0.55 else 700
                click = sine(freq, 0.04, amp, fade=0.005)
                out.append(np.concatenate([click, silence(unit_s - 0.04)]))
    return np.concatenate(out)

# Groups are counted in pulses of the bottom number (eighth notes here).
meters = {
    "4/4  (4 beats, each split in 2)":      [2, 2, 2, 2],
    "3/4  (waltz: 3 beats, each split in 2)": [2, 2, 2],
    "6/8  (2 beats, each split in 3)":      [3, 3],
    "5/4  (grouped 3 + 2 beats)":           [6, 4],
    "7/8  (grouped 2 + 2 + 3)":             [2, 2, 3],
}
for name, groups in meters.items():
    print(name, "-> pulses per bar:", sum(groups))
    hear(click_bar(groups, unit_s=0.2))

# %% [markdown] id="0e2ace92"
# Check what PyTheory reports for beats per bar (in quarter-note units):

# %% id="db1c3dd4" outputId="dad98dd9-37b8-4b8d-a822-ec5a800473b6"
for ts in ["4/4", "3/4", "6/8", "12/8", "7/8"]:
    print(ts, "→", TimeSignature.from_string(ts).beats_per_measure, "quarter-note beats per bar")

# %% [markdown] id="0de3068e"
# ### Simple vs. compound: the same six pulses, grouped two ways
#
# **3/4** and **6/8** both contain six eighth-note pulses per bar, but they group them differently. In simple 3/4, there are three quarter-note beats, each divided into two eighth notes (**1**-and **2**-and **3**-and). In compound 6/8, there are usually two dotted-quarter beats, each divided into three eighth notes (**1**-la-li **2**-la-li). That compound grouping often gives 6/8 (and 12/8) a rolling feel, heard in jigs, some blues, and gospel. The feel also depends on tempo and performance.

# %% id="06d164d3" outputId="bbb88028-8aa1-4cb5-ba88-d68dd8288510"
print("3/4: 2+2+2")
hear(click_bar([2, 2, 2], unit_s=0.2, cycles=3))
print("6/8: 3+3")
hear(click_bar([3, 3], unit_s=0.2, cycles=3))

# %% [markdown] id="25e710d8"
# ### Syncopation: playing against the beat
#
# Group eight even eighth-note pulses as **3 + 3 + 2** instead of **4 + 4** and you get the tresillo pattern, heard in many musical styles. Against a steady 4/4 beat, some group accents land between quarter-note beats, creating a syncopated feel. The grouping alone is not a different time signature; syncopation describes how accents relate to the underlying meter.

# %% id="c4d9fbc9" outputId="421c2992-84d9-4c3b-9f25-01d43d37b094"
print("straight 4+4"); hear(click_bar([4, 4], unit_s=0.18, cycles=3))
print("syncopated 3+3+2"); hear(click_bar([3, 3, 2], unit_s=0.18, cycles=3))

# %% [markdown] id="jlkPDiOhaueP"
# > **Key idea of Part 10:** Rhythm is durations (all relative to the beat) plus meter (which beats are accented). Time signatures describe the grouping.

# %% [markdown] id="40aa282e"
# # Part 11 · Capstone: compose with everything you've learned
#
# Time to use the whole toolkit. We'll write an 8-bar piece in **C major**:
#
# * **Harmony:** two 4-bar phrases. Phrase 1 is **I – V – vi – IV** (leaves home, ends *open* on a subdominant). Phrase 2 is **I – IV – V7 – I**, using the T→S→D→T journey ending with the **V7 → I** authentic cadence.
# * **Melody:** mostly *chord tones* (stable), with a few stepwise *passing notes* between them.
# * **Bass:** the root of each chord.
# * **Rhythm:** 4/4 with a rock drum pattern.
#
# First the harmony, and PyTheory's analysis of it:

# %% colab={"base_uri": "https://localhost:8080/"} id="6e778c73" outputId="616903f2-d0dc-480d-9f7c-94fd5a656f61"
chord_symbols = ["C", "G", "Am", "F", "C", "F", "G7", "C"]
chords = [Chord.from_symbol(s) for s in chord_symbols]
print("Numerals:", analyze_progression(chords, "C"))
print("Cadences found (bar index, type):", find_cadences(chords, "C"))

# %% [markdown] id="d15fd063"
# Now write the arrangement. Each part (like a track in a recording session) gets its own sound. In this example, `synth` and `envelope` choose a sound and how it changes over time; `volume`, `lowpass`, and `reverb` adjust its level and effects. These are sound-design settings, not music-theory terms:

# %% id="86b16c25" outputId="52d358b4-b4d7-438a-9827-db63dfbcf164"
score = Score("4/4", bpm=100)
score.drums("rock", repeats=8)

pad    = score.part("pad",    synth="triangle", envelope="pad",   volume=0.30)
melody = score.part("melody", synth="saw",      envelope="pluck", volume=0.35, lowpass=2800, reverb=0.2)
bass   = score.part("bass",   synth="sine",     envelope="pluck", volume=0.55)

# Harmony: one chord per bar, dropped an octave so it sits under the melody
for ch in chords:
    pad.add(ch.transpose(-12), Duration.WHOLE)

# Melody, 4 beats per bar. (Non-chord "passing" notes are marked in comments.)
Q = Duration.QUARTER
bars = [
    ["E5", "G5", "E5", "C5"],     # C : all chord tones
    ["D5", "B4", "D5", "G5"],     # G : all chord tones
    ["C5", "E5", "D5", "C5"],     # Am: D is a passing note
    ["A4", "C5", "A4", "G4"],     # F : G is a passing note into the next bar
    ["E5", "E5", "D5", "C5"],     # C : stepwise descent
    ["C5", "A4", "C5", "F5"],     # F
    ["D5", "F5", "D5", "B4"],     # G7: F is the 7th, B is the leading tone
]
for bar in bars:
    for n in bar:
        melody.add(n, Q)
melody.add("C5", Duration.WHOLE)   # B -> C: the leading tone resolves, final bar

# Bass: root notes, two half notes per bar
for root in ["C3", "G2", "A2", "F2", "C3", "F2", "G2"]:
    bass.add(root, Duration.HALF).add(root, Duration.HALF)
bass.add("C3", Duration.WHOLE)

score.ring_out()
hear_score(score)

# %% [markdown] id="uHSnPNeJbTrG"
# PyTheory's cadence finder reads the harmony like a student of music would: bar 2 is a **half cadence** (C → G, a comma), bar 3 is a **deceptive** swerve (G → Am), bar 5 is a **plagal** "Amen" (F → C), bar 7 is another half cadence (F → G7, the pause *before* the end), and the last bar is an **authentic-family** V7 → I full stop (the detector calls this voicing *imperfect authentic*). (The indices are zero-based positions of each cadence's *second* chord.)
#
# 🎧 Listen for the things you can now name: the **T → S → D → T** shape, the tension in bar 7 (**G7**, with its tritone), and the relief of the final **V7 → I**.
#
# 🧪 **Remix it** — each change teaches something:
#
# 1. Change `bpm=100` to `70` or `140`. (Tempo.)
# 2. Replace the last chord symbol `"C"` with `"Am"` (and its bass note with `"A2"`). That's a **deceptive cadence**. How does the ending feel?
# 3. Change melody notes to be *only* chord tones, or *only* passing notes. Which sounds more settled?
# 4. Switch every chord symbol and melody note to another key. Use `Key("G","major").progression(...)` to get the chords automatically.
# 5. Try minor: `Key("A","minor").progression("i","iv","V","i")`.

# %% [markdown] id="43c8be44"
# # Part 12 · Recap: the whole chain of ideas
#
# | Concept | The "why" in one line |
# |---|---|
# | **Pitch** | A pure tone has one frequency; pitch is how high or low a sound is perceived. |
# | **Octave (2:1)** | The 2nd harmonic of every note, so it feels like "the same note." |
# | **Consonance** | Simple ratios often support consonance; timbre, register, context, and culture matter too. |
# | **12 notes** | Stacking fifths nearly closes after 12 steps; 12-TET shares the small mismatch across the fifths. |
# | **Interval** | A frequency ratio, named by size (letters counted) and quality (semitones). |
# | **Major scale** | A seven-note segment of the fifths chain gives the familiar W-W-H-W-W-W-H pattern. |
# | **Modes** | The same 7 notes, with each one in turn as "home." |
# | **Key / circle of fifths** | Slide the 7-link window one step → add one sharp (or flat). |
# | **Triads** | Stacked thirds (echoing harmonics 4:5:6); quality depends on third sizes. |
# | **Function** | Tonic = rest, subdominant = departure, dominant = tension (leading tone + tritone). |
# | **Rhythm** | Durations relative to the beat, with meter deciding which beats are accented. |
#
# ## 🧠 Practice challenges
# Use PyTheory to answer these yourself:
#
# 1. **Spell it:** What are the notes of E♭ major? Of F♯ minor? (`TonedScale` / `Key`)
# 2. **Count the accidentals:** Which major key has 4 flats? (loop over `Key(...).signature`)
# 3. **Name that chord:** What does `Chord([T("A4"), T("C5"), T("E5"), T("G5")]).identify()` return? Why?
# 4. **Interval detective:** How many semitones in a major 6th? Use `C4.interval_to(C4 + n)` to check.
# 5. **Compose:** Write a 4-bar melody over **vi – IV – I – V** in C major. Which chord is the "tonic"? How does the loop feel?
# 6. **Mode hunt:** Play the C-major *notes* but with **G** as home. Which mode is that? What's different about the 7th degree?
#
# ## Where to go next
# * PyTheory guides: [Working with Scales](https://pytheory.org/guide/scales.html), [Working with Chords](https://pytheory.org/guide/chords.html), [Sequencing](https://pytheory.org/guide/sequencing.html), [Musical Systems](https://pytheory.org/guide/systems.html) (non-Western tunings), and the [Cookbook](https://pytheory.org/guide/cookbook.html).
# * Next theory topics: **secondary dominants**, **non-chord tones**, **modulation**, **voice-leading rules**, **extended chords** (9ths, 11ths), and **jazz harmony**. PyTheory has functions for several of these (`detect_secondary_dominant`, `analyze_non_chord_tones`, `check_voice_leading`).
#
# > *"Theory is just a vocabulary for what you already hear."* Now you have the words, and, more importantly, the reasons.
