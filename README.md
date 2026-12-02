# Sign Language to Text Translator (ASL)

Python reads the hand (OpenCV + MediaPipe + ML). C# does the word prediction (DSA).
They talk through a text file: `shared/results.txt`.

## Folders
- `python/`  - hand capture, dataset, model
- `csharp/`  - WordPredictor (Visual Studio project)
- `shared/`  - words.txt, phrases.txt, results.txt
- `results/` - charts and test results
- `docs/`    - proposal and notes

## Progress
- [x] Module 1: hand capture (Python) + word predictor with List, recursion, sorting (C#)
- [ ] Module 2: dataset and model
- [ ] Module 3: Trie and the rest of the DSA
- [ ] Module 4: connect Python and C#
- [ ] Module 5: testing, Power BI dashboard, demo

## Run
Python: `cd python`, `pip install -r requirements.txt`, `python hand_capture.py`
C#: open `csharp/WordPredictor/WordPredictor.csproj` in Visual Studio, press F5
