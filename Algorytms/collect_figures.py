"""Copy every result figure into Figures/, ordered for the report, with an index and a caption per figure.

Figures/<NN_section>/<NN_name>.png, sections in report order (final benchmark first, then each algorithm), and
Figures/README.md: a table per section with the file, a ready caption (in Polish, for the report) and the source.
The PNGs are copies of Results/; rerun after regenerating any result.

Usage (from the repo root):
    .venv/Scripts/python -m Algorytms.collect_figures
"""
import shutil

from Algorytms.common.data import ROOT, RESULTS_DIR

OUT = ROOT / "Figures"

# (section folder, section title, [(source under Results/, new file name, caption)])
GRU_EXP = [("disp_h16", "hidden 16"), ("disp_h64", "hidden 64"), ("disp_h32_w10", "okno 10 klatek (0,1 s)"),
           ("disp_h32_w50", "okno 50 klatek (0,5 s)"), ("disp_h32_w100", "okno 100 klatek (1 s)")]
GRU_INPUT = [("disp_h32", "velocity_only", "tylko prędkości (wariant referencyjny)"),
             ("full_h32", "position_velocity_acceleration", "pozycja + prędkość + przyspieszenie"),
             ("posonly_h32", "position_only", "tylko pozycje"),
             ("pos_h32", "position_velocity", "pozycja + prędkość")]
SECTIONS = [
    ("01_final_benchmark", "Finałowy benchmark (najlepsza konfiguracja każdego algorytmu)", [
        ("benchmark/mean_error_vs_horizon.png", "01_mean_error_vs_horizon.png",
         "Średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla najlepszych konfiguracji wszystkich algorytmów "
         "(skala logarytmiczna)."),
        ("benchmark/relative_to_kalman.png", "02_relative_to_kalman.png",
         "Średni błąd każdego algorytmu podzielony przez średni błąd filtru Kalmana; wartości poniżej 1 oznaczają "
         "model lepszy od filtru Kalmana."),
        ("benchmark/median_error_vs_horizon.png", "03_median_error_vs_horizon.png",
         "Mediana błędu położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s, finałowy benchmark."),
        ("benchmark/p95_error_vs_horizon.png", "04_p95_error_vs_horizon.png",
         "95. percentyl błędu położenia (błędy w najgorszych 5 % predykcji) dla horyzontów 0,1; 0,5; 1; 2 i 5 s, finałowy benchmark."),
        ("benchmark/within_10cm.png", "05_share_within_10cm.png",
         "Odsetek predykcji, których błąd nie przekracza 10 cm, dla horyzontów 0,1; 0,5; 1; 2 i 5 s."),
    ]),
    ("02_all_models_comparison", "Porównanie wybranych modeli wszystkich algorytmów (z modelem stałej prędkości)", [
        ("comparison/mean_error_vs_horizon.png", "01_mean_error_vs_horizon.png",
         "Średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla wybranych modeli wszystkich algorytmów, łącznie z modelem "
         "stałej prędkości (oś obcięta na 10 m)."),
        ("comparison/median_error_vs_horizon.png", "02_median_error_vs_horizon.png",
         "Mediana błędu położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla wybranych modeli wszystkich algorytmów."),
        ("comparison/relative_to_kalman.png", "03_relative_to_kalman.png",
         "Błąd wybranych modeli względem filtru Kalmana (poniżej 1 = lepiej niż filtr Kalmana, oś obcięta na 3)."),
    ]),
    ("03_baselines", "Modele odniesienia", [
        ("baselines/constant_velocity/error_vs_horizon.png", "01_constant_velocity_error_vs_horizon.png",
         "Model stałej prędkości (powtarzanie ostatniego przesunięcia): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
        ("baselines/linear_ar/error_vs_horizon.png", "02_linear_autoregression_error_vs_horizon.png",
         "Autoregresja liniowa (20 przesunięć): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych); model rozbiega się przy "
         "iterowaniu."),
    ]),
    ("04_kalman_filter", "Filtr Kalmana", [
        ("kalman/sweep_fine/fine_mean_error.png", "01_setting_sweep_mean_error.png",
         "Filtr Kalmana (model stałej prędkości), trajektorie walidacyjne: średni błąd dla horyzontów 0,1; 0,5; 1; 2 "
         "i 5 s dla 11 z 23 badanych ustawień prędkości (0,005–1,679 m/s); romb: wybrane 0,250 m/s (kompromis między horyzontami)."),
        ("kalman/sweep_fine/fine_relative_error.png", "02_setting_sweep_relative_error.png",
         "Filtr Kalmana, trajektorie walidacyjne: błąd każdego ustawienia prędkości względem najlepszego ustawienia dla "
         "danego horyzontu; romb: wybrane 0,250 m/s, kompromis: na żadnym horyzoncie nie jest najlepsze, ale nigdzie nie odstaje wyraźnie."),
        ("kalman/sweep_fine/fine_sweep.png", "03_fine_setting_sweep_validation.png",
         "Filtr Kalmana: gęsty przegląd 23 ustawień prędkości (0,005–1,679 m/s, skala logarytmiczna); wybór na trajektoriach walidacyjnych (pełne punkty), wyniki testowe tylko raportowane (puste kwadraty). Linia przerywana: wybrane 0,250 m/s (kompromis między horyzontami)."),
        ("kalman/cv_0.250mps/error_vs_horizon.png", "04_selected_0.250mps_error_vs_horizon.png",
         "Wybrany filtr Kalmana (ustawienie 0,250 m/s, kompromis między horyzontami wybrany na walidacji): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
    ]),
    ("05_particle_filter", "Filtr cząsteczkowy", [
        ("particle/sweep/noise_heatmap_0.1s.png", "01_noise_sweep_heatmap_0.1s.png",
         "Filtr cząsteczkowy (1000 cząstek): średni błąd na horyzoncie 0,1 s dla kombinacji szumu procesu "
         "i szerokości funkcji wiarygodności."),
        ("particle/sweep/noise_heatmap_1s.png", "02_noise_sweep_heatmap_1s.png",
         "Filtr cząsteczkowy: średni błąd na horyzoncie 1 s dla kombinacji szumu procesu i szerokości funkcji "
         "wiarygodności."),
        ("particle/sweep/grid_particles_effect.png", "03_effect_of_particle_count.png",
         "Wpływ liczby cząstek (100–5000) i odsetka zachowywanych najlepszych cząstek na średni błąd predykcji."),
        ("particle/sweep/grid_heatmap_0.01s.png", "04_particles_x_elite_heatmap_0.01s.png",
         "Filtr cząsteczkowy: średni błąd na horyzoncie 0,01 s w funkcji liczby cząstek i odsetka zachowywanych "
         "cząstek."),
        ("particle/sweep/grid_heatmap_0.1s.png", "05_particles_x_elite_heatmap_0.1s.png",
         "Filtr cząsteczkowy: średni błąd na horyzoncie 0,1 s w funkcji liczby cząstek i odsetka zachowywanych "
         "cząstek."),
        ("particle/sweep/grid_heatmap_1s.png", "06_particles_x_elite_heatmap_1s.png",
         "Filtr cząsteczkowy: średni błąd na horyzoncie 1 s w funkcji liczby cząstek i odsetka zachowywanych "
         "cząstek."),
        ("particle/sweep/grid_runtime.png", "07_runtime_vs_particle_count.png",
         "Czas działania filtru cząsteczkowego na całym zbiorze testowym w funkcji liczby cząstek."),
        ("particle/best/error_vs_horizon.png", "08_selected_error_vs_horizon.png",
         "Wybrany filtr cząsteczkowy (5000 cząstek, 100 %, 0,504 m/s, wiarygodność 0,2 cm): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
        ("particle/convergence/convergence.png", "09_convergence_after_cold_start.png",
         "Zbieżność po zimnym starcie: średni błąd filtru cząsteczkowego i filtru Kalmana w funkcji liczby próbek "
         "od startu (961 startów); oba filtry dają sensowne predykcje od 2. próbki."),
    ]),
    ("06_gru", "Sieć GRU", [
        ("gru/disp_h32_k10/error_vs_horizon.png", "01_selected_10step_error_vs_horizon.png",
         "Wybrana sieć GRU (wejście: prędkości, hidden 32, okno 0,2 s, 10 kroków naraz): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
        ("gru/disp_h32_k10/training_curve.png", "02_selected_10step_training_curve.png",
         "Wybrana sieć GRU (10 kroków naraz): strata treningowa i walidacyjna oraz błąd walidacyjny w kolejnych "
         "epokach."),
        ("gru/experiments_relative_to_kalman.png", "03_experiments_relative_to_kalman.png",
         "Eksperymenty z siecią GRU (rozmiar sieci, długość okna, wyjście 10-krokowe): błąd względem filtru "
         "Kalmana."),
    ] + [(f"gru/{d}/error_vs_horizon.png", f"{4 + 2 * k:02d}_input_{n}_error_vs_horizon.png",
          f"Sieć GRU, reprezentacja wejścia: {c} (hidden 32, okno 0,2 s, wyjście 1 krok): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych).") for k, (d, n, c) in enumerate(GRU_INPUT) for _ in [0]]
      + [(f"gru/{d}/training_curve.png", f"{5 + 2 * k:02d}_input_{n}_training_curve.png",
          f"Sieć GRU, reprezentacja wejścia: {c}: krzywe uczenia.") for k, (d, n, c) in enumerate(GRU_INPUT)]
      + [(f"gru/{d}/{f}.png", f"{12 + 2 * k + j:02d}_experiment_{d.replace('disp_', '')}_{f}.png",
          f"Sieć GRU, eksperyment: {c} (wejście: prędkości, wyjście 1 krok): "
          + ("średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)." if f == "error_vs_horizon" else "krzywe uczenia."))
         for k, (d, c) in enumerate(GRU_EXP) for j, f in enumerate(("error_vs_horizon", "training_curve"))]),
    ("07_lstm", "Sieć LSTM (badanie LSTM vs GRU, 5 seedów na wariant)", [
        ("lstm/error_vs_horizon.png", "01_study_error_vs_horizon.png",
         "Badanie LSTM vs GRU: średni błąd dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla wszystkich wariantów (punkty: średnia z 5 seedów, "
         "pionowe odcinki: zakres min–max między seedami)."),
        ("lstm/relative_to_gru.png", "02_study_relative_to_gru.png",
         "Badanie LSTM vs GRU: błąd wariantów względem bazowej sieci GRU (punkty: średnia z 5 seedów, pionowe odcinki: zakres min–max)."),
        ("lstm/best/error_vs_horizon.png", "03_selected_lstm_b_error_vs_horizon.png",
         "Wybrana sieć LSTM B (wejście: prędkości i przyspieszenia, hidden 32, 10 kroków naraz, seed 4): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
        ("lstm/best/training_curve.png", "04_selected_lstm_b_training_curve.png",
         "Wybrana sieć LSTM B: krzywe uczenia."),
    ]),
    ("08_transformer", "Transformer (3 warianty, 5 seedów na wariant)", [
        ("transformer/error_vs_horizon.png", "01_study_error_vs_horizon.png",
         "Badanie transformerów: średni błąd dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla wariantów T1–T3 na tle bazowej sieci GRU "
         "i LSTM B (punkty: średnia z 5 seedów, pionowe odcinki: zakres min–max)."),
        ("transformer/relative_to_gru.png", "02_study_relative_to_gru.png",
         "Badanie transformerów: błąd względem bazowej sieci GRU (punkty: średnia z 5 seedów, pionowe odcinki: zakres min–max)."),
        ("transformer/best/error_vs_horizon.png", "03_selected_t3_error_vs_horizon.png",
         "Wybrany transformer T3 (okno 1 s w 10 fragmentach — patchach, d = 20, 10 kroków naraz, seed 3): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
        ("transformer/best/training_curve.png", "04_selected_t3_training_curve.png",
         "Wybrany transformer T3: krzywe uczenia."),
    ]),
    ("09_depth", "Głębsze sieci rekurencyjne (2 i 3 warstwy, 5 seedów na wariant)", [
        ("depth/error_vs_horizon.png", "01_study_error_vs_horizon.png",
         "Badanie głębokości: średni błąd dla horyzontów 0,1; 0,5; 1; 2 i 5 s dla sieci GRU i LSTM B z 1, 2 i 3 warstwami rekurencyjnymi (punkty: średnia z 5 seedów, pionowe odcinki: zakres min–max)."),
        ("depth/relative_to_gru.png", "02_study_relative_to_gru.png",
         "Badanie głębokości: błąd względem bazowej sieci GRU (1 warstwa) dla sieci GRU i LSTM B z 1, 2 i 3 warstwami (punkty: średnia z 5 seedów, pionowe odcinki: zakres min–max)."),
    ]),
    ("10_kalman_learned", "Uczone filtry Kalmana (A gradient, B siatka, C EM, D Optuna), IMM i model Zuo", [
        ("kalman_learned/relative_linear.png", "01_relative_linear.png",
         "Filtry liniowe z parametrami uczonymi metodami A–D (CV, CA, adaptacyjne Q, IMM): błąd względem dotychczasowego filtru Kalmana 0,250 m/s, 20 trajektorii testowych (poniżej 1 = lepiej)."),
        ("kalman_learned/relative_imm_zuo.png", "02_relative_imm_zuo.png",
         "IMM prosta/zakręt dla progów 5°, 10° i 20° oraz modele Zuo (EKF, IMM CV + EKF, Monte Carlo): błąd względem dotychczasowego filtru Kalmana 0,250 m/s."),
        ("kalman_learned/em_vs_prediction.png", "03_em_vs_prediction.png",
         "Filtr CV uczony metodą EM: log-wiarygodność zbioru uczącego (lewo) i błąd predykcji 0,1 s na zbiorze walidacyjnym (prawo) po kolejnych iteracjach; linia przerywana: przeszukiwanie siatki (B)."),
        ("kalman_learned/em_convergence.png", "04_em_convergence.png",
         "Zbieżność EM dla filtrów CV i CA: log-wiarygodność względem wartości końcowej (góra) i natężenie szumu procesu q w każdej osi (dół)."),
        ("kalman_learned/grid_heatmap.png", "05_grid_heatmap.png",
         "Metoda B: błąd predykcji 0,1 s na zbiorze walidacyjnym w funkcji q i skali wariancji pomiaru r (ramka: najlepsza para)."),
        ("kalman_learned/optuna_trials.png", "06_optuna_trials.png",
         "Metoda D (Optuna, 120 prób): błąd walidacyjny 0,1 s filtru z adaptacyjnym Q w funkcji mnożnika bazowego Q, progu NIS i współczynnika podbicia."),
        ("kalman_learned/segmentation.png", "07_segmentation.png",
         "Podział na lot prosty i zakręty: etykiety na fragmencie trajektorii testowej (próg 10°) oraz odsetek klatek prostych w zbiorze uczącym dla progów 5°, 10° i 20°."),
        ("kalman_learned/imm_grid.png", "08_imm_grid.png",
         "IMM, metoda B: błąd walidacyjny 0,1 s dla punktów startowych na prostej i na zakręcie w funkcji q filtru danego trybu."),
        ("kalman_learned/zuo_alpha.png", "09_zuo_alpha.png",
         "Model Zuo i in. wyuczony na zbiorze uczącym: siła wzdłuż kierunku lotu α(s) dla wszystkich lotów oraz trybów aktywnego i bezczynnego, na tle rozkładu prędkości."),
        ("kalman_learned/zuo_mc/error_vs_horizon.png", "10_zuo_mc_error_vs_horizon.png",
         "Model Zuo, symulacja Monte Carlo (100 przebiegów, bez filtru): średni błąd położenia dla horyzontów 0,1; 0,5; 1; 2 i 5 s (20 trajektorii testowych)."),
    ]),
]


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    lines = ["# Rysunki do sprawozdania\n",
             "Wszystkie wykresy z wynikami, ułożone w kolejności sprawozdania. Kopie z `Results/`, odtwarzane "
             "komendą `python -m Algorytms.collect_figures`. Opisy i tabele wyników: "
             "[ALGORITHMS.md](../ALGORITHMS.md), [Results/benchmark/README.md](../Results/benchmark/README.md).\n"]
    n = 0
    for folder, title, figs in SECTIONS:
        (OUT / folder).mkdir(parents=True)
        lines += [f"\n## {folder[:2]}. {title}\n", "| plik | podpis | źródło |", "|---|---|---|"]
        for src, name, caption in figs:
            shutil.copy2(RESULTS_DIR / src, OUT / folder / name)
            lines.append(f"| [{name}]({folder}/{name}) | {caption} | `Results/{src}` |")
            n += 1
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    missing = {p.relative_to(RESULTS_DIR).as_posix() for p in RESULTS_DIR.rglob("*.png") if "viewer" not in p.parts} \
        - {src for _, _, figs in SECTIONS for src, _, _ in figs}
    print(f"{n} figures in {len(SECTIONS)} sections -> {OUT}")
    if missing:
        print("not collected:", sorted(missing))


if __name__ == "__main__":
    main()
