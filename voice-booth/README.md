# Voice booth

Record or upload a voice sample, type words, get audio in that voice. Everything runs in the browser; recordings are never uploaded.

- Voice model: [Pocket TTS by Kyutai](https://huggingface.co/kyutai/pocket-tts), CC BY 4.0, INT8 ONNX export by [KevinAHM](https://huggingface.co/KevinAHM/pocket-tts-onnx). Loaded from Hugging Face; its memory is shortened from 1000 to 560 steps in the browser.
- `engine/worker.js`, `tokenizer.js`, `binary.js`: adapted from pocket-tts-js, MIT, (c) 2026 vlapky.
- Noise cleanup: [DeepFilterNet3](https://www.npmjs.com/package/@lofcz/deepfilternet-web), MIT or Apache-2.0, loaded from jsDelivr.
- `engine/ort*`: ONNX Runtime Web 1.20.1, MIT, Microsoft (memory cap lowered to 1 GB for iPhones; array unpacking and for-of compiled to plain indexing, to avoid a Safari bug).
- `engine/lamejs.js`: @breezystack/lamejs 1.2.7, LGPL-3.0.

Only clone your own voice, or one you have permission to use.
