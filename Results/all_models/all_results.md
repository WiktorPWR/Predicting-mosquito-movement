# Wszystkie modele: błąd położenia [cm], 20 trajektorii testowych

Warianty uczone na 5 seedach: średnia z seedów (patrz uwaga na końcu). Pogrubiono najlepszy wynik w kolumnie. „rozb.” = model rozbiegł się (błąd powyżej 10 000 cm).


## Średni błąd

| model | wariant / metoda | 0,01 s | 0,05 s | 0,1 s | 0,2 s | 0,5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| ***Modele odniesienia*** | | | | | | | | | | |
| Stała prędkość | brak parametrów | 0.15 | 0.85 | 1.83 | 4.16 | 13.7 | 34.8 | 86.4 | 142 | 256 |
| Autoregresja liniowa | najmniejsze kwadraty | 0.14 | 0.86 | 2.08 | 6.04 | 37.9 | 259 | 6270 | rozb. | rozb. |
| ***Filtr Kalmana i filtr cząsteczkowy*** | | | | | | | | | | |
| Kalman CV | przegląd (0,250 m/s) | 0.17 | 0.84 | 1.74 | 3.92 | 12.9 | 33.3 | 82.9 | 137 | 246 |
| Kalman CV | A gradient | 0.28 | 0.89 | 1.66 | 3.67 | 12.1 | 31.5 | 79.0 | 131 | 236 |
| Kalman CV | B siatka | 0.27 | 0.88 | 1.67 | 3.67 | 12.2 | 31.7 | 79.7 | 132 | 239 |
| Kalman CV | C EM | 0.15 | 0.87 | 1.84 | 4.19 | 13.6 | 34.6 | 85.4 | 140 | 252 |
| Kalman CV, adaptacyjne Q | D Optuna | 0.28 | 0.89 | 1.67 | 3.67 | 12.1 | 31.5 | 79.2 | 131 | 237 |
| Kalman CA | C EM | 0.21 | 1.54 | 4.49 | 15.2 | 87.1 | 335 | 1320 | 2963 | 8176 |
| IMM prosta/zakręt 5° | C EM | 0.15 | 0.87 | 1.85 | 4.21 | 13.7 | 34.7 | 85.5 | 140 | 252 |
| IMM prosta/zakręt 10° | C EM | 0.15 | 0.87 | 1.85 | 4.20 | 13.6 | 34.6 | 85.4 | 140 | 252 |
| IMM prosta/zakręt 20° | C EM | 0.15 | 0.87 | 1.84 | 4.19 | 13.6 | 34.6 | 85.4 | 140 | 252 |
| IMM prosta/zakręt 10° | B siatka | 0.21 | 0.85 | 1.69 | 3.76 | 12.4 | 32.3 | 80.9 | 134 | 241 |
| Filtr cząsteczkowy | przegląd | 0.22 | 1.02 | 2.05 | 4.45 | 13.9 | 34.6 | 84.5 | 139 | 249 |
| ***Model Zuo i in.*** | | | | | | | | | | |
| Zuo EKF (tryb aktywny) | regresja bayesowska + EM | 0.16 | 0.82 | 1.69 | 3.78 | 12.4 | 32.6 | 84.6 | 143 | 263 |
| Zuo IMM (CV + EKF) | regresja bayesowska + EM | 0.16 | 0.83 | 1.69 | 3.77 | 12.2 | 31.4 | 79.0 | 131 | 239 |
| Zuo Monte Carlo | regresja bayesowska + EM | 0.17 | 0.85 | 1.67 | 3.73 | 12.0 | 29.3 | 64.6 | **94.4** | **137** |
| ***GRU (1 seed)*** | | | | | | | | | | |
| GRU tylko prędkości, 1 krok | h32, okno 20 | 0.11 | 0.55 | 1.21 | 3.35 | 14.2 | 38.9 | 94.1 | 153 | 272 |
| GRU poz.+prędk.+przysp., 1 krok | h32, okno 20 | 0.10 | 0.54 | 1.27 | 3.80 | 18.2 | 55.9 | 148 | 244 | 389 |
| GRU tylko pozycje, 1 krok | h32, okno 20 | 0.23 | 2.08 | 6.09 | 20.8 | 123 | 248 | 309 | 368 | 401 |
| GRU pozycja+prędkość, 1 krok | h32, okno 20 | 0.25 | 2.50 | 8.72 | 52.3 | 180 | 259 | 304 | 312 | 312 |
| GRU prędkości, 1 krok | h16 | 0.11 | 0.64 | 1.40 | 3.58 | 14.5 | 40.7 | 100 | 161 | 283 |
| GRU prędkości, 1 krok | h64 | **0.10** | 0.48 | 1.08 | 3.19 | 15.1 | 47.2 | 148 | 273 | 540 |
| GRU prędkości, 1 krok | okno 10 | 0.11 | 0.57 | 1.20 | 3.18 | 12.9 | 33.6 | 79.3 | 128 | 227 |
| GRU prędkości, 1 krok | okno 50 | 0.10 | 0.51 | 1.11 | 3.21 | 14.8 | 47.2 | 146 | 267 | 541 |
| GRU prędkości, 1 krok | okno 100 | 0.10 | 0.51 | 1.08 | 3.00 | 12.8 | 36.8 | 94.8 | 157 | 283 |
| GRU prędkości, 10 kroków | h32, okno 20 (wybrana) | 0.11 | 0.47 | 0.98 | 2.62 | 10.9 | 32.6 | 94.4 | 169 | 343 |
| ***Badanie LSTM vs GRU (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU bazowa | h32 | 0.11 | 0.48 | 0.98 | 2.60 | 10.7 | 31.7 | 90.7 | 161 | 317 |
| LSTM A | h32 | 0.11 | 0.45 | 0.93 | 2.53 | 10.5 | 30.7 | 85.0 | 147 | 273 |
| LSTM A' | h28 (ta sama liczba param.) | 0.11 | 0.46 | 0.94 | 2.56 | 10.7 | 32.5 | 94.9 | 169 | 328 |
| LSTM B | wejście 6 (z przysp.) | 0.11 | 0.43 | 0.88 | 2.47 | 10.2 | 29.1 | 75.8 | 126 | 226 |
| GRU-B | wejście 6 (z przysp.) | 0.11 | 0.46 | 0.93 | 2.54 | 10.4 | 30.3 | 85.2 | 151 | 295 |
| LSTM C | okno 50 | 0.11 | 0.45 | 0.92 | 2.50 | 10.5 | 32.2 | 95.2 | 172 | 341 |
| LSTM C | okno 100 | 0.11 | 0.45 | 0.93 | 2.51 | 10.6 | 32.3 | 94.7 | 170 | 337 |
| ***Transformer (średnia z 5 seedów)*** | | | | | | | | | | |
| Transformer T1 | d 20, okno 20 | 0.12 | 0.61 | 1.20 | 2.89 | 10.6 | 27.6 | 64.2 | 98.9 | 160 |
| Transformer T2 | d 32, okno 20 | 0.12 | 0.61 | 1.21 | 2.89 | 10.6 | 27.6 | 65.0 | 101 | 169 |
| Transformer T3 | d 20, okno 1 s w patchach | 0.12 | 0.58 | 1.15 | 2.82 | 10.5 | **27.3** | **64.0** | 100.0 | 169 |
| ***Głębsze sieci (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU 2 warstwy | h32 | 0.10 | 0.42 | 0.86 | 2.42 | 10.3 | 30.3 | 83.7 | 145 | 280 |
| GRU 3 warstwy | h32 | 0.10 | 0.40 | 0.84 | 2.41 | 10.4 | 31.1 | 87.6 | 154 | 298 |
| LSTM B 2 warstwy | h32 | 0.10 | 0.40 | 0.83 | 2.38 | 10.4 | 30.9 | 87.6 | 155 | 300 |
| LSTM B 3 warstwy | h32 | 0.10 | **0.38** | **0.81** | **2.34** | 10.3 | 31.2 | 90.0 | 160 | 315 |
| ***Modele wybrane do benchmarku (1 seed)*** | | | | | | | | | | |
| LSTM B, seed 4 | wybrany | 0.11 | 0.43 | 0.89 | 2.49 | **10.1** | 27.8 | 68.3 | 109 | 190 |
| Transformer T3, seed 3 | wybrany | 0.12 | 0.58 | 1.15 | 2.83 | 10.5 | 27.6 | 65.0 | 102 | 174 |

## Maksymalny błąd (najgorszy przypadek)

| model | wariant / metoda | 0,01 s | 0,05 s | 0,1 s | 0,2 s | 0,5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| ***Modele odniesienia*** | | | | | | | | | | |
| Stała prędkość | brak parametrów | 1.41 | 6.87 | 15.0 | 30.1 | 80.5 | 169 | 364 | 587 | 1011 |
| Autoregresja liniowa | najmniejsze kwadraty | 1.09 | 5.82 | 12.0 | 27.8 | 135 | 875 | rozb. | rozb. | rozb. |
| ***Filtr Kalmana i filtr cząsteczkowy*** | | | | | | | | | | |
| Kalman CV | przegląd (0,250 m/s) | 1.43 | 6.38 | 13.2 | 29.1 | 71.5 | 154 | 317 | 522 | 914 |
| Kalman CV | A gradient | 2.46 | 7.28 | 11.6 | 26.0 | 63.9 | 142 | 285 | 439 | 776 |
| Kalman CV | B siatka | 2.62 | 7.30 | 11.9 | 25.5 | 62.6 | 138 | 297 | 460 | 761 |
| Kalman CV | C EM | 1.30 | 6.52 | 14.5 | 29.8 | 79.9 | 166 | 359 | 580 | 1001 |
| Kalman CV, adaptacyjne Q | D Optuna | 2.62 | 7.34 | 11.8 | 25.4 | 63.3 | 141 | 284 | 437 | 765 |
| Kalman CA | C EM | 1.91 | 13.3 | 34.2 | 106 | 566 | 2343 | 8482 | rozb. | rozb. |
| IMM prosta/zakręt 5° | C EM | 1.31 | 6.52 | 14.5 | 29.8 | 79.9 | 166 | 359 | 580 | 1001 |
| IMM prosta/zakręt 10° | C EM | 1.30 | 6.52 | 14.5 | 29.9 | 79.9 | 166 | 358 | 579 | 1000 |
| IMM prosta/zakręt 20° | C EM | 1.31 | 6.52 | 14.5 | 29.8 | 79.8 | 166 | 358 | 579 | 1001 |
| IMM prosta/zakręt 10° | B siatka | 1.73 | 6.45 | 12.2 | 27.3 | 67.3 | 146 | 312 | 483 | 833 |
| Filtr cząsteczkowy | przegląd | 6.89 | 8.76 | 15.4 | 33.1 | 84.3 | 171 | 398 | 594 | 940 |
| ***Model Zuo i in.*** | | | | | | | | | | |
| Zuo EKF (tryb aktywny) | regresja bayesowska + EM | 1.27 | 6.11 | 13.0 | 28.1 | 64.6 | 128 | 246 | 365 | 598 |
| Zuo IMM (CV + EKF) | regresja bayesowska + EM | 1.27 | 6.18 | 13.0 | 28.3 | 65.4 | 130 | 251 | 373 | 614 |
| Zuo Monte Carlo | regresja bayesowska + EM | 1.25 | 5.62 | 12.2 | 26.9 | 65.7 | 128 | **221** | **306** | **450** |
| ***GRU (1 seed)*** | | | | | | | | | | |
| GRU tylko prędkości, 1 krok | h32, okno 20 | **1.02** | 5.72 | 12.3 | 23.6 | 64.4 | 131 | 298 | 497 | 889 |
| GRU poz.+prędk.+przysp., 1 krok | h32, okno 20 | 1.09 | 5.32 | 12.9 | 24.1 | 68.1 | 160 | 450 | 616 | 948 |
| GRU tylko pozycje, 1 krok | h32, okno 20 | 1.44 | 8.98 | 22.4 | 64.0 | 281 | 587 | 797 | 792 | 791 |
| GRU pozycja+prędkość, 1 krok | h32, okno 20 | 1.66 | 13.2 | 55.7 | 784 | 1030 | 1018 | 1099 | 1058 | 1110 |
| GRU prędkości, 1 krok | h16 | 1.10 | 5.14 | 11.1 | 27.1 | 72.4 | 145 | 336 | 530 | 926 |
| GRU prędkości, 1 krok | h64 | 1.08 | 5.71 | 12.9 | 21.9 | 55.4 | 145 | 347 | 552 | 948 |
| GRU prędkości, 1 krok | okno 10 | 1.08 | 5.56 | 12.9 | 28.1 | 61.8 | 122 | 242 | 358 | 578 |
| GRU prędkości, 1 krok | okno 50 | 1.13 | 4.47 | **9.37** | 20.2 | 65.6 | 164 | 387 | 613 | 1142 |
| GRU prędkości, 1 krok | okno 100 | 1.20 | 6.81 | 14.6 | 20.1 | 56.4 | 121 | 253 | 384 | 683 |
| GRU prędkości, 10 kroków | h32, okno 20 (wybrana) | 1.12 | 5.72 | 12.5 | 19.5 | 59.1 | 141 | 327 | 510 | 858 |
| ***Badanie LSTM vs GRU (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU bazowa | h32 | 1.11 | 4.80 | 10.7 | **19.3** | 56.0 | 131 | 303 | 476 | 793 |
| LSTM A | h32 | 1.13 | 4.80 | 10.7 | 21.1 | 57.8 | 136 | 300 | 463 | 754 |
| LSTM A' | h28 (ta sama liczba param.) | 1.12 | 4.95 | 10.1 | 19.7 | 57.7 | 137 | 306 | 470 | 792 |
| LSTM B | wejście 6 (z przysp.) | 1.16 | 4.76 | 10.5 | 20.0 | 54.7 | 133 | 288 | 434 | 736 |
| GRU-B | wejście 6 (z przysp.) | 1.10 | 5.19 | 10.7 | 20.4 | 57.2 | 140 | 319 | 504 | 849 |
| LSTM C | okno 50 | 1.18 | 4.69 | 10.3 | 19.5 | 58.7 | 147 | 328 | 530 | 918 |
| LSTM C | okno 100 | 1.14 | 4.50 | 10.8 | 20.1 | 57.4 | 136 | 327 | 506 | 883 |
| ***Transformer (średnia z 5 seedów)*** | | | | | | | | | | |
| Transformer T1 | d 20, okno 20 | 1.10 | 6.08 | 10.0 | 22.4 | 54.4 | 115 | 232 | 336 | 531 |
| Transformer T2 | d 32, okno 20 | 1.10 | 6.05 | 9.99 | 22.3 | **54.2** | **112** | 229 | 342 | 551 |
| Transformer T3 | d 20, okno 1 s w patchach | 1.09 | 5.17 | 10.2 | 21.4 | 54.5 | 117 | 239 | 345 | 546 |
| ***Głębsze sieci (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU 2 warstwy | h32 | 1.11 | 4.36 | 9.71 | 19.7 | 54.6 | 132 | 289 | 451 | 755 |
| GRU 3 warstwy | h32 | 1.10 | **4.31** | 9.83 | 20.5 | 55.0 | 130 | 284 | 441 | 741 |
| LSTM B 2 warstwy | h32 | 1.11 | 4.88 | 10.3 | 20.3 | 55.1 | 135 | 295 | 454 | 763 |
| LSTM B 3 warstwy | h32 | 1.10 | 4.37 | 9.44 | 19.4 | 56.3 | 138 | 303 | 477 | 795 |
| ***Modele wybrane do benchmarku (1 seed)*** | | | | | | | | | | |
| LSTM B, seed 4 | wybrany | 1.15 | 5.45 | 10.4 | 19.9 | 56.0 | 137 | 303 | 454 | 776 |
| Transformer T3, seed 3 | wybrany | 1.09 | 5.31 | 10.3 | 20.9 | 56.1 | 116 | 255 | 356 | 526 |

## Mediana błędu

| model | wariant / metoda | 0,01 s | 0,05 s | 0,1 s | 0,2 s | 0,5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| ***Modele odniesienia*** | | | | | | | | | | |
| Stała prędkość | brak parametrów | 0.09 | 0.68 | 1.55 | 3.58 | 11.6 | 29.7 | 76.0 | 130 | 243 |
| Autoregresja liniowa | najmniejsze kwadraty | 0.10 | 0.73 | 1.86 | 5.54 | 36.5 | 248 | 5907 | rozb. | rozb. |
| ***Filtr Kalmana i filtr cząsteczkowy*** | | | | | | | | | | |
| Kalman CV | przegląd (0,250 m/s) | 0.13 | 0.68 | 1.49 | 3.37 | 10.9 | 28.3 | 72.9 | 125 | 234 |
| Kalman CV | A gradient | 0.23 | 0.76 | 1.42 | 3.10 | 9.92 | 26.2 | 69.2 | 121 | 227 |
| Kalman CV | B siatka | 0.21 | 0.75 | 1.44 | 3.11 | 10.0 | 26.4 | 69.8 | 122 | 229 |
| Kalman CV | C EM | 0.10 | 0.68 | 1.53 | 3.57 | 11.7 | 29.8 | 75.1 | 128 | 239 |
| Kalman CV, adaptacyjne Q | D Optuna | 0.22 | 0.76 | 1.44 | 3.10 | 9.92 | 26.2 | 69.3 | 121 | 228 |
| Kalman CA | C EM | 0.15 | 1.20 | 3.41 | 11.5 | 66.7 | 258 | 1016 | 2283 | 6303 |
| IMM prosta/zakręt 5° | C EM | 0.10 | 0.68 | 1.54 | 3.58 | 11.7 | 29.9 | 75.3 | 128 | 239 |
| IMM prosta/zakręt 10° | C EM | 0.10 | 0.68 | 1.54 | 3.58 | 11.7 | 29.8 | 75.2 | 128 | 239 |
| IMM prosta/zakręt 20° | C EM | 0.10 | 0.68 | 1.54 | 3.57 | 11.7 | 29.8 | 75.1 | 128 | 239 |
| IMM prosta/zakręt 10° | B siatka | 0.17 | 0.72 | 1.46 | 3.22 | 10.4 | 27.2 | 71.0 | 123 | 230 |
| Filtr cząsteczkowy | przegląd | 0.17 | 0.89 | 1.81 | 3.92 | 11.8 | 29.5 | 74.2 | 126 | 234 |
| ***Model Zuo i in.*** | | | | | | | | | | |
| Zuo EKF (tryb aktywny) | regresja bayesowska + EM | 0.11 | 0.66 | 1.43 | 3.22 | 10.5 | 28.3 | 79.1 | 139 | 261 |
| Zuo IMM (CV + EKF) | regresja bayesowska + EM | 0.11 | 0.66 | 1.43 | 3.21 | 10.3 | 26.7 | 71.8 | 127 | 242 |
| Zuo Monte Carlo | regresja bayesowska + EM | 0.13 | 0.72 | 1.45 | 3.20 | 10.1 | 25.4 | 59.5 | 90.0 | **127** |
| ***GRU (1 seed)*** | | | | | | | | | | |
| GRU tylko prędkości, 1 krok | h32, okno 20 | 0.07 | 0.44 | 1.03 | 2.96 | 12.9 | 36.2 | 87.6 | 142 | 250 |
| GRU poz.+prędk.+przysp., 1 krok | h32, okno 20 | 0.07 | 0.42 | 1.10 | 3.41 | 16.8 | 53.5 | 147 | 244 | 398 |
| GRU tylko pozycje, 1 krok | h32, okno 20 | 0.18 | 1.77 | 5.30 | 18.6 | 111 | 235 | 292 | 347 | 385 |
| GRU pozycja+prędkość, 1 krok | h32, okno 20 | 0.22 | 2.32 | 7.95 | 24.5 | 108 | 239 | 283 | 293 | 294 |
| GRU prędkości, 1 krok | h16 | 0.08 | 0.51 | 1.19 | 3.09 | 12.9 | 37.2 | 92.0 | 147 | 246 |
| GRU prędkości, 1 krok | h64 | **0.07** | 0.38 | 0.92 | 2.84 | 13.9 | 45.5 | 149 | 290 | 588 |
| GRU prędkości, 1 krok | okno 10 | 0.07 | 0.45 | 1.00 | 2.80 | 12.1 | 31.7 | 73.9 | 120 | 220 |
| GRU prędkości, 1 krok | okno 50 | 0.07 | 0.41 | 0.95 | 2.82 | 13.5 | 44.9 | 143 | 257 | 495 |
| GRU prędkości, 1 krok | okno 100 | 0.07 | 0.40 | 0.90 | 2.57 | 11.2 | 33.4 | 91.3 | 153 | 278 |
| GRU prędkości, 10 kroków | h32, okno 20 (wybrana) | 0.08 | 0.38 | 0.80 | 2.17 | 8.87 | 28.0 | 87.8 | 164 | 341 |
| ***Badanie LSTM vs GRU (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU bazowa | h32 | 0.08 | 0.38 | 0.80 | 2.15 | 8.74 | 27.2 | 83.1 | 154 | 319 |
| LSTM A | h32 | 0.07 | 0.35 | 0.74 | 2.09 | 8.50 | 25.9 | 76.3 | 136 | 260 |
| LSTM A' | h28 (ta sama liczba param.) | 0.07 | 0.36 | 0.76 | 2.11 | 8.72 | 27.5 | 87.7 | 165 | 337 |
| LSTM B | wejście 6 (z przysp.) | 0.07 | 0.33 | 0.70 | 2.04 | 8.38 | 24.6 | 67.7 | 116 | 214 |
| GRU-B | wejście 6 (z przysp.) | 0.07 | 0.36 | 0.74 | 2.10 | 8.53 | 25.7 | 76.3 | 140 | 285 |
| LSTM C | okno 50 | 0.07 | 0.35 | 0.74 | 2.06 | 8.53 | 27.0 | 87.4 | 168 | 354 |
| LSTM C | okno 100 | 0.07 | 0.35 | 0.75 | 2.07 | 8.64 | 27.5 | 87.8 | 166 | 341 |
| ***Transformer (średnia z 5 seedów)*** | | | | | | | | | | |
| Transformer T1 | d 20, okno 20 | 0.08 | 0.49 | 0.99 | 2.39 | 8.80 | 23.8 | 57.5 | 89.4 | 141 |
| Transformer T2 | d 32, okno 20 | 0.08 | 0.49 | 1.00 | 2.39 | 8.70 | 23.6 | 58.2 | 92.3 | 152 |
| Transformer T3 | d 20, okno 1 s w patchach | 0.08 | 0.47 | 0.94 | 2.32 | 8.59 | **23.2** | **56.1** | **89.0** | 153 |
| ***Głębsze sieci (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU 2 warstwy | h32 | 0.07 | 0.32 | 0.68 | 2.00 | 8.37 | 25.5 | 74.6 | 134 | 271 |
| GRU 3 warstwy | h32 | 0.07 | 0.30 | 0.66 | 2.00 | 8.50 | 26.2 | 79.5 | 147 | 301 |
| LSTM B 2 warstwy | h32 | 0.07 | 0.31 | 0.66 | 1.98 | 8.47 | 26.2 | 79.0 | 147 | 292 |
| LSTM B 3 warstwy | h32 | 0.07 | **0.29** | **0.64** | **1.94** | 8.40 | 26.3 | 82.6 | 154 | 315 |
| ***Modele wybrane do benchmarku (1 seed)*** | | | | | | | | | | |
| LSTM B, seed 4 | wybrany | 0.07 | 0.33 | 0.71 | 2.05 | **8.20** | 23.2 | 59.3 | 96.9 | 163 |
| Transformer T3, seed 3 | wybrany | 0.08 | 0.46 | 0.94 | 2.32 | 8.63 | 23.4 | 57.3 | 92.0 | 162 |

## 95. percentyl błędu

| model | wariant / metoda | 0,01 s | 0,05 s | 0,1 s | 0,2 s | 0,5 s | 1 s | 2 s | 3 s | 5 s |
|---|---|---|---|---|---|---|---|---|---|---|
| ***Modele odniesienia*** | | | | | | | | | | |
| Stała prędkość | brak parametrów | 0.45 | 2.12 | 4.16 | 9.31 | 31.6 | 80.4 | 190 | 300 | 516 |
| Autoregresja liniowa | najmniejsze kwadraty | 0.37 | 1.98 | 4.43 | 12.5 | 72.5 | 491 | rozb. | rozb. | rozb. |
| ***Filtr Kalmana i filtr cząsteczkowy*** | | | | | | | | | | |
| Kalman CV | przegląd (0,250 m/s) | 0.48 | 2.04 | 3.92 | 8.74 | 30.2 | 77.6 | 183 | 288 | 495 |
| Kalman CV | A gradient | 0.66 | 1.99 | 3.72 | 8.52 | 29.6 | 75.0 | 175 | 274 | 470 |
| Kalman CV | B siatka | 0.68 | 2.01 | 3.71 | 8.42 | 29.7 | 75.5 | 177 | 277 | 475 |
| Kalman CV | C EM | 0.48 | 2.24 | 4.32 | 9.41 | 31.2 | 79.3 | 188 | 297 | 509 |
| Kalman CV, adaptacyjne Q | D Optuna | 0.69 | 2.01 | 3.72 | 8.46 | 29.6 | 75.3 | 176 | 275 | 472 |
| Kalman CA | C EM | 0.58 | 3.98 | 11.8 | 39.7 | 224 | 858 | 3367 | 7533 | rozb. |
| IMM prosta/zakręt 5° | C EM | 0.48 | 2.25 | 4.34 | 9.45 | 31.3 | 79.4 | 188 | 297 | 510 |
| IMM prosta/zakręt 10° | C EM | 0.48 | 2.24 | 4.32 | 9.42 | 31.2 | 79.4 | 188 | 297 | 509 |
| IMM prosta/zakręt 20° | C EM | 0.48 | 2.24 | 4.32 | 9.41 | 31.2 | 79.3 | 188 | 297 | 509 |
| IMM prosta/zakręt 10° | B siatka | 0.54 | 1.97 | 3.71 | 8.45 | 29.7 | 76.3 | 179 | 281 | 482 |
| Filtr cząsteczkowy | przegląd | 0.51 | 2.18 | 4.22 | 9.34 | 31.1 | 78.3 | 183 | 287 | 494 |
| ***Model Zuo i in.*** | | | | | | | | | | |
| Zuo EKF (tryb aktywny) | regresja bayesowska + EM | 0.47 | 2.04 | 3.85 | 8.40 | 28.3 | 71.1 | 163 | 251 | 422 |
| Zuo IMM (CV + EKF) | regresja bayesowska + EM | 0.47 | 2.05 | 3.87 | 8.44 | 28.3 | 71.2 | 163 | 251 | 421 |
| Zuo Monte Carlo | regresja bayesowska + EM | 0.43 | 1.93 | 3.69 | 8.32 | 27.8 | 65.5 | **134** | **185** | **272** |
| ***GRU (1 seed)*** | | | | | | | | | | |
| GRU tylko prędkości, 1 krok | h32, okno 20 | 0.31 | 1.33 | 2.67 | 6.99 | 27.9 | 71.3 | 167 | 271 | 484 |
| GRU poz.+prędk.+przysp., 1 krok | h32, okno 20 | 0.29 | 1.34 | 2.77 | 7.69 | 35.5 | 101 | 239 | 377 | 626 |
| GRU tylko pozycje, 1 krok | h32, okno 20 | 0.58 | 4.44 | 12.5 | 40.6 | 215 | 459 | 559 | 581 | 633 |
| GRU pozycja+prędkość, 1 krok | h32, okno 20 | 0.54 | 4.98 | 19.3 | 286 | 506 | 544 | 561 | 563 | 566 |
| GRU prędkości, 1 krok | h16 | 0.34 | 1.54 | 3.14 | 7.79 | 29.6 | 78.9 | 191 | 310 | 590 |
| GRU prędkości, 1 krok | h64 | **0.29** | 1.21 | 2.40 | 6.56 | 28.7 | 81.6 | 230 | 403 | 760 |
| GRU prędkości, 1 krok | okno 10 | 0.32 | 1.40 | 2.76 | 6.69 | **24.5** | **61.5** | 146 | 236 | 401 |
| GRU prędkości, 1 krok | okno 50 | 0.31 | 1.23 | 2.48 | 6.73 | 29.2 | 83.2 | 232 | 433 | 882 |
| GRU prędkości, 1 krok | okno 100 | 0.31 | 1.25 | 2.49 | 6.56 | 27.2 | 73.4 | 174 | 278 | 482 |
| GRU prędkości, 10 kroków | h32, okno 20 (wybrana) | 0.32 | 1.18 | 2.34 | 6.13 | 25.9 | 72.4 | 183 | 301 | 554 |
| ***Badanie LSTM vs GRU (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU bazowa | h32 | 0.32 | 1.19 | 2.34 | 6.09 | 25.6 | 71.8 | 183 | 301 | 546 |
| LSTM A | h32 | 0.32 | 1.13 | 2.25 | 5.92 | 25.4 | 70.5 | 176 | 290 | 504 |
| LSTM A' | h28 (ta sama liczba param.) | 0.32 | 1.15 | 2.28 | 6.02 | 25.9 | 74.2 | 192 | 314 | 557 |
| LSTM B | wejście 6 (z przysp.) | 0.31 | 1.10 | 2.15 | 5.77 | 24.6 | 66.7 | 159 | 254 | 441 |
| GRU-B | wejście 6 (z przysp.) | 0.32 | 1.15 | 2.25 | 5.92 | 25.0 | 69.4 | 178 | 299 | 550 |
| LSTM C | okno 50 | 0.31 | 1.12 | 2.21 | 5.87 | 25.8 | 74.6 | 196 | 322 | 574 |
| LSTM C | okno 100 | 0.31 | 1.13 | 2.22 | 5.89 | 25.9 | 74.4 | 191 | 314 | 570 |
| ***Transformer (średnia z 5 seedów)*** | | | | | | | | | | |
| Transformer T1 | d 20, okno 20 | 0.36 | 1.47 | 2.81 | 6.81 | 25.0 | 61.6 | 134 | 202 | 327 |
| Transformer T2 | d 32, okno 20 | 0.35 | 1.47 | 2.81 | 6.80 | 25.1 | 62.3 | 137 | 208 | 340 |
| Transformer T3 | d 20, okno 1 s w patchach | 0.35 | 1.41 | 2.72 | 6.69 | 25.0 | 62.2 | 136 | 206 | 336 |
| ***Głębsze sieci (średnia z 5 seedów)*** | | | | | | | | | | |
| GRU 2 warstwy | h32 | 0.31 | 1.08 | 2.13 | 5.68 | 24.8 | 69.7 | 176 | 287 | 513 |
| GRU 3 warstwy | h32 | 0.30 | 1.05 | 2.07 | 5.61 | 25.1 | 71.1 | 178 | 288 | 507 |
| LSTM B 2 warstwy | h32 | 0.30 | 1.04 | 2.04 | 5.53 | 24.9 | 70.7 | 178 | 289 | 507 |
| LSTM B 3 warstwy | h32 | 0.29 | **1.01** | **1.99** | **5.46** | 25.1 | 71.3 | 182 | 300 | 541 |
| ***Modele wybrane do benchmarku (1 seed)*** | | | | | | | | | | |
| LSTM B, seed 4 | wybrany | 0.31 | 1.09 | 2.18 | 5.83 | 24.6 | 65.5 | 148 | 229 | 394 |
| Transformer T3, seed 3 | wybrany | 0.35 | 1.42 | 2.73 | 6.73 | 25.1 | 62.2 | 136 | 206 | 335 |

## Jak czytać wykres pudełkowy

Dla jednego modelu i jednego horyzontu (np. 1 s) mamy ok. 72 000 błędów, po jednym na każdy punkt startowy
predykcji. Średnia opisuje je jedną liczbą, ale nie mówi, czy model myli się zwykle trochę, czy zwykle mało i raz
na jakiś czas bardzo. Wykres pudełkowy pokazuje cały rozkład tych błędów (poziomo: błąd w cm, **im bardziej w lewo,
tym lepiej**; oś jest logarytmiczna, więc stały odstęp oznacza stały *stosunek* błędów):

| element | co oznacza |
|---|---|
| **lewy brzeg pudełka** | 25. percentyl: w 25 % predykcji błąd jest mniejszy |
| **linia w pudełku** | mediana (50. percentyl): połowa predykcji ma błąd mniejszy, połowa większy; to „typowy” błąd |
| **prawy brzeg pudełka** | 75. percentyl: w 75 % predykcji błąd jest mniejszy |
| **pudełko** | środkowe 50 % predykcji; jego szerokość (rozstęp międzykwartylowy) mówi, jak bardzo błąd się zmienia |
| **wąs po prawej** | sięga do 95. percentyla: tylko 5 % predykcji ma błąd większy |
| **romb** | średnia; jest zwykle na prawo od mediany, bo kilka dużych błędów ją podnosi |
| **krzyżyk** | maksimum: największy błąd ze wszystkich predykcji (najgorszy przypadek) |

Wąsa po lewej nie ma: błąd nie może być mniejszy niż 0 i nikogo nie interesuje, jak mały jest najmniejszy.

Jak porównywać modele:
- **Przesunięcie całego pudełka w lewo** = model jest lepszy w typowym przypadku (porównaj medianę).
- **Szerokie pudełko lub długi wąs** = błąd jest nieprzewidywalny: raz mały, raz duży.
- **Duża odległość między medianą a rombem, albo krzyżyk daleko za wąsem** = kilka rzadkich, bardzo dużych błędów.
  Przy średniej takie przypadki zawyżają wynik, przy medianie nie.
- Dwa modele ze zbliżoną średnią mogą się różnić: jeden ma ciasne pudełko i długi ogon rzadkich pomyłek, drugi
  szerokie pudełko, ale bez skrajnych przypadków. O tym, który lepszy, decyduje zastosowanie: do celowania w komara
  ważne jest, żeby *nigdy* się nie pomylić mocno (maksimum, 95. percentyl), do ogólnego przewidywania lotu wystarcza
  dobry typowy błąd (mediana).
- Wykres dotyczy jednego horyzontu. Ten sam model może być najlepszy na 0,1 s i przeciętny na 5 s.

Uwaga o modelach uczonych 5 razy (z różnymi seedami): ich pudełko jest uśrednione po seedach, czyli każdy kwartyl,
średnia i maksimum to średnia z 5 uczeń. Maksimum jest przez to średnią z pięciu największych błędów, nie jednym
największym błędem ze wszystkich pięciu sieci.

