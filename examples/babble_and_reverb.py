"""Example: Combining background babble, room reverberation, and microphone EQ."""

import numpy as np

import noise_studio


def main() -> None:
    sr = 16000
    t = np.arange(int(1.2 * sr), dtype=np.float32) / sr

    def synth_voice(f0: float) -> noise_studio.Audio:
        wave = 0.3 * np.sin(2.0 * np.pi * f0 * t) + 0.15 * np.sin(4.0 * np.pi * f0 * t)
        return noise_studio.Audio(samples=wave.astype(np.float32), sample_rate=sr)

    target = synth_voice(145.0)
    target.transcript = "please schedule a meeting for tomorrow morning"

    babble_pool = [synth_voice(115.0), synth_voice(185.0), synth_voice(220.0)]

    pipeline = noise_studio.Compose(
        [
            noise_studio.AddBackgroundBabble(babble_pool, num_speakers=(2, 3), snr=(4, 10)),
            noise_studio.Reverb(rt60=0.45, wet_dry=0.4),
            noise_studio.MicrophoneProfile("laptop"),
        ],
        seed=99,
    )

    out = pipeline(target)
    print("Transcript preserved:", out.transcript)
    print("Transcript valid:", out.transcript_valid)
    print("Background speakers:", len(out.metadata.get("background_speakers", [])))


if __name__ == "__main__":
    main()
