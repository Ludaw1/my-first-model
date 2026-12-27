# my-first-model

A small neural network that reads handwritten digits, trained from scratch.
Draw a digit on the page and it guesses which one it is. It runs entirely in the
browser: no API, no key, and drawings never leave the device.

## How it works

1. **Data**: 60,000 labelled digits to learn from, and 10,000 kept back as a test (MNIST).
2. **Training** (`train.py`): the network guesses, measures how wrong it was, and nudges
   its 235,146 numbers to do slightly better. It repeats that about 14,000 times.
3. **Test**: it is scored once on the 10,000 digits it never saw.
4. **Use** (`model.js`): the page loads those numbers from `model.json` and does the same sums.

## Train it yourself

```
pip install -r requirements.txt
python train.py
```

It takes a couple of minutes on an ordinary computer. The settings at the top of
`train.py` are the ones to play with: try `HIDDEN = [32]` or `EPOCHS = 3` and compare the scores.
After retraining, raise every `v=1` in `index.html` and `app.js` so browsers fetch the new model.

## Put it online

On GitHub: **Settings > Pages > Deploy from a branch**, choose the branch and **/ (root)**.
To run it on a computer, use `python3 -m http.server` and open http://localhost:8000.

## Data

The digits are MNIST, by Yann LeCun, Corinna Cortes and Christopher J.C. Burges,
downloaded from the `mnist-data` npm package. They are not stored in this repo.
