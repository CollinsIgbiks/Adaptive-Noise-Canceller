# Datasets

The evaluation uses two public datasets. They are never committed to this
repository. `python scripts/download_data.py` downloads them (about 0.8 GB) into
`data/`, checks them against the publishers' MD5 sums and unpacks what is needed.

| Dataset | Used here | License |
|---|---|---|
| [LibriSpeech](https://www.openslr.org/12) | `dev-clean` (speech) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [DEMAND](https://zenodo.org/records/1227121) | Channel 1 of the 16 kHz versions of TCAR (car), DWASHING (washing room), PCAFETER (cafeteria) and STRAFFIC (street traffic) | Treated as [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), see below |

## Credits

- V. Panayotov, G. Chen, D. Povey and S. Khudanpur, "LibriSpeech: an ASR corpus
  based on public domain audio books", ICASSP 2015.
- J. Thiemann, N. Ito and E. Vincent, "The Diverse Environments Multi-channel
  Acoustic Noise Database (DEMAND): A database of multichannel environmental noise
  recordings", 2013.

## License of DEMAND

The dataset page names two licenses: its description and the authors' PDF say
CC BY-SA 3.0, its sidebar says CC BY 4.0. This project follows the stricter one.
Any published audio that contains DEMAND noise is credited, marked as modified
(resampled, filtered and mixed) and shared under CC BY-SA 3.0. The code stays MIT.