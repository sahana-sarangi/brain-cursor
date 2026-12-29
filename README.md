# Brain-cursor decoder

Decodes cursor movement from recordings of motor cortex neurons.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python decode_cursor.py --demo    # simple linear decoder on made-up data
python test_kalman.py             # checks for kalman.py
python compare.py --demo          # linear decoder vs. Kalman filter
```

For real data, download a session such as `indy_20161005_06.mat` from the link
below, put it in this folder, and pass its name instead of `--demo`.

## Files

| File | What it does |
|---|---|
| `decode_cursor.py` | Loads a session, counts spikes, trains and scores a linear decoder |
| `kalman.py` | Kalman filter decoder |
| `test_kalman.py` | Tests for the Kalman filter |
| `compare.py` | Scores both decoders on the same held-out data |

## Results

![Accuracy lost between days](pairs.png)

## Credits

Data: O'Doherty, Cardoso, Makin and Sabes (2020), *Nonhuman Primate Reaching with
Multichannel Sensorimotor Cortex Electrophysiology*, https://zenodo.org/record/3854034
(CC BY 4.0).

Claude wrote the data loading, linear decoder, comparison script, tests, and the outline
of `kalman.py`.
