"""
Real-time noise reduction using Dual-task Learning Network (DTLN).

This module keeps only the pieces needed by the detector: a streaming wrapper
around the two TFLite DTLN models. Audio is consumed in ``block_shift``-sized
chunks so overlapping analysis windows do not get reprocessed.
"""

import os
from collections import deque

import numpy as np
import tensorflow as tf

_MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


class DTLNNoiseReducer:
    """DTLN enhancement for one ``block_shift`` of new audio at a time."""

    def __init__(self, sample_rate=16000):
        self.sample_rate = sample_rate
        self.block_len_ms = 32
        self.block_shift_ms = 8

        self.block_len = int(np.round(self.sample_rate * (self.block_len_ms / 1000)))
        self.block_shift = int(np.round(self.sample_rate * (self.block_shift_ms / 1000)))

        self.interpreter_1 = tf.lite.Interpreter(
            model_path=os.path.join(_MODEL_DIR, "model_quant_1.tflite")
        )
        self.interpreter_1.allocate_tensors()
        self.interpreter_2 = tf.lite.Interpreter(
            model_path=os.path.join(_MODEL_DIR, "model_quant_2.tflite")
        )
        self.interpreter_2.allocate_tensors()

        self.input_details_1 = self.interpreter_1.get_input_details()
        self.output_details_1 = self.interpreter_1.get_output_details()
        self.input_details_2 = self.interpreter_2.get_input_details()
        self.output_details_2 = self.interpreter_2.get_output_details()

        self.states_1 = np.zeros(self.input_details_1[1]["shape"]).astype("float32")
        self.states_2 = np.zeros(self.input_details_2[1]["shape"]).astype("float32")

        self.in_buffer = np.zeros(self.block_len, dtype="float32")
        self.out_buffer = np.zeros(self.block_len, dtype="float32")

    def _enhance_block(self, audio_block):
        in_block_fft = np.fft.rfft(audio_block)
        in_mag = np.abs(in_block_fft)
        in_phase = np.angle(in_block_fft)

        in_mag = np.reshape(in_mag, (1, 1, -1)).astype("float32")

        self.interpreter_1.set_tensor(self.input_details_1[1]["index"], self.states_1)
        self.interpreter_1.set_tensor(self.input_details_1[0]["index"], in_mag)
        self.interpreter_1.invoke()

        out_mask = self.interpreter_1.get_tensor(self.output_details_1[0]["index"])
        self.states_1 = self.interpreter_1.get_tensor(self.output_details_1[1]["index"])

        estimated_complex = in_mag * out_mask * np.exp(1j * in_phase)
        estimated_block = np.fft.irfft(estimated_complex)
        estimated_block = np.reshape(estimated_block, (1, 1, -1)).astype("float32")

        self.interpreter_2.set_tensor(self.input_details_2[1]["index"], self.states_2)
        self.interpreter_2.set_tensor(self.input_details_2[0]["index"], estimated_block)
        self.interpreter_2.invoke()

        enhanced_block = self.interpreter_2.get_tensor(self.output_details_2[0]["index"])
        self.states_2 = self.interpreter_2.get_tensor(self.output_details_2[1]["index"])

        return np.squeeze(enhanced_block)

    def enhance_shift(self, samples):
        """Consume ``block_shift`` new samples and return ``block_shift`` enhanced samples."""
        samples = np.asarray(samples, dtype="float32")
        if samples.shape[0] != self.block_shift:
            raise ValueError(f"Expected {self.block_shift} samples, got {samples.shape[0]}")

        self.in_buffer[:-self.block_shift] = self.in_buffer[self.block_shift:]
        self.in_buffer[-self.block_shift:] = samples

        enhanced = self._enhance_block(self.in_buffer)

        self.out_buffer[:-self.block_shift] = self.out_buffer[self.block_shift:]
        self.out_buffer[-self.block_shift:] = 0
        self.out_buffer += np.squeeze(enhanced)

        return self.out_buffer[: self.block_shift].copy()


class NoiseReducerStream:
    """Buffered streaming wrapper around :class:`DTLNNoiseReducer`.

    ``feed()`` accepts arbitrary-length audio and ``read()`` returns enhanced
    audio. Because DTLN consumes fixed ``block_shift`` chunks, output can lag
    input by less than one block; callers should ``read()`` the number of
    samples they need for the next analysis hop.
    """

    def __init__(self, sample_rate=16000):
        self.reducer = DTLNNoiseReducer(sample_rate=sample_rate)
        self.block_shift = self.reducer.block_shift
        self._pending_input = np.empty(0, dtype="float32")
        self._pending_output = deque()

    def feed(self, samples):
        samples = np.asarray(samples, dtype="float32").reshape(-1)
        if samples.size == 0:
            return

        if self._pending_input.size:
            samples = np.concatenate((self._pending_input, samples))

        pos = 0
        while samples.size - pos >= self.block_shift:
            chunk = samples[pos : pos + self.block_shift]
            enhanced = self.reducer.enhance_shift(chunk)
            self._pending_output.extend(enhanced.tolist())
            pos += self.block_shift

        self._pending_input = samples[pos:].copy()

    def read(self, count):
        count = min(int(count), len(self._pending_output))
        if count <= 0:
            return np.empty(0, dtype="float32")
        return np.fromiter(
            (self._pending_output.popleft() for _ in range(count)),
            dtype="float32",
            count=count,
        )

    def available(self):
        return len(self._pending_output)

    def process(self, samples, out_len=None):
        """Convenience wrapper: feed ``samples`` and read ``out_len`` samples."""
        self.feed(samples)
        return self.read(len(samples) if out_len is None else out_len)
