# Reference-transcript accuracy on VCTK (249 clips, 21 speakers)

Content WER treats spelling variants (colour/color) and contractions (I'm/I am) as equal.

| Accent | n | WER small.en | WER large-v3-turbo | content WER small.en | content WER large-v3-turbo |
|---|---|---|---|---|---|
| all | 249 | 1.2 % | 1.2 % | 0.9 % | 0.8 % |
| American | 60 | 0.9 % | 0.8 % | 0.7 % | 0.5 % |
| Australian | 24 | 0.0 % | 0.3 % | 0.0 % | 0.0 % |
| British | 12 | 0.0 % | 0.6 % | 0.0 % | 0.0 % |
| Canadian | 24 | 1.3 % | 2.0 % | 0.0 % | 0.7 % |
| English | 12 | 3.9 % | 3.4 % | 3.4 % | 2.8 % |
| Indian | 36 | 1.3 % | 1.3 % | 1.3 % | 0.9 % |
| Irish | 36 | 1.7 % | 1.8 % | 1.3 % | 1.5 % |
| Scottish | 33 | 1.2 % | 0.7 % | 0.7 % | 0.2 % |
| SouthAfrican | 12 | 1.7 % | 1.1 % | 0.0 % | 0.6 % |

| Model | clips with ≥1 error (raw) | clips with ≥1 content error | device | s / clip |
|---|---|---|---|---|
| small.en | 12 % | 9 % | cpu | 1.76 |
| large-v3-turbo | 11 % | 7 % | cuda | 0.41 |

Clips with a content error: only small.en wrong: 9, only large-v3-turbo wrong: 3, both differ from the script, identically: 11, both differ from the script, differently: 3
