# Roadmap BEAT-Engine-Fork (erstellt 22.11.2026, nachgeführt 30.12.2026 mit den Entscheidungen des Besitzers vom 28.12.)

Ziel des Besitzers: Line-Array- und Hornsimulationen bis 20 kHz mit großen Netzen (z. B. zwei Hörner, 300 mm
Höhe bei λ/12 und 16 kHz; 40 Treiber in einem 1300-mm-Schlitz), auf Mac (Metal) und gemieteter CUDA-GPU, mit
nachweisbarer Genauigkeit statt Raten. Details und Messwerte: [`docs/FMM_PLAN.md` auf `hmatrix-dev`, fester Stand `143e756`](https://github.com/ttakoprivate/BEAT_Engine/blob/143e756139ac0f8d771ff355b3ae5851b95be426/docs/FMM_PLAN.md).

Zuständigkeit: **C** = Claude (hat als Einziger Zugriff auf den Mac des Besitzers), **G** = ChatGPT (Linux/CPU),
**B** = Besitzer (Entscheidungen, GPU-Kosten, Merge). Aufgaben für ChatGPT tragen das Label **`aufgabe-chatgpt`** (danach filtert die automatische Übernahme). Das Label `chatgpt` aus `docs/COLLABORATION.md` existiert ebenfalls und kennzeichnet Zuständigkeit, löst aber keine automatische Übernahme aus.

## Stand

| Bereich | Stand |
|---|---|
| Speicher-Fork (Metal, CUDA, Split-Verfeinerung) | fertig; Float32-Standardpfad 10–20 kHz, h343: Pegelabweichung (nur Betrag) ≤ 0,08 dB gegenüber Float64, auch in Nullstellen; der maximale komplexe relative Fehler je Ausgabe wird mit Schritt 2 nachgereicht |
| Solverdiagnose (Fehlerschätzung des Lösers) | PR #2, Approve von G für `8722d12` |
| H-Matrix-Prototyp (`hmatrix-dev`) | PR #3, dritte Review-Runde; **Speicher der H-Matrix** (c64, ohne Löser und Prozess) 28 % / 16 % / 9 % der dichten Matrix bei 11k / 22k / 43k, nicht zu verwechseln mit dem Spitzen-RSS des Prozesses (6,2 / 16,7 / 21,4 GB, [Messbericht](https://github.com/ttakoprivate/BEAT_Engine/blob/143e756139ac0f8d771ff355b3ae5851b95be426/docs/FMM_PLAN.md#L214-L220)); Gesamtaufbau auf dem Mac (Metal) 30 s (11k) und 63 s (22k) nach der Rekompressionsoptimierung, 157 s (43k) davor ([Metal-Aufbau](https://github.com/ttakoprivate/BEAT_Engine/blob/143e756139ac0f8d771ff355b3ae5851b95be426/docs/FMM_PLAN.md#L253-L264)). Alle Zeiten sind **dokumentierte Einzelmessungen** ohne abwechselnde Wiederholungen, Median und Spannweite, also keine Leistungsaussage nach `docs/Benchmarking.md` |

## Schritte

| # | Schritt | Wer | Abnahmekriterium | Aufwand | hängt ab von |
|---|---|---|---|---|---|
| 1 | PR #2 (Solverdiagnose) und #3 abschließen | C, G | Approve von G, Merge durch B. PR #2 ist nur eine **Solverdiagnose**: Fehler beim Aufbau der Matrix (Float32-Assemblierung) sieht sie prinzipbedingt nicht. Eine Aussage zur Gesamtgenauigkeit erst mit einem Test gegen eine unabhängig assemblierte Float64-Dichtreferenz (Qualifikationssatz aus Schritt 2; der Indikator aus Schritt 4 entfällt) | ~0,5 Tag | – |
| 2 | Fehlerschätzung je Ausgabe und Anregung (Polaren, Membrangeschwindigkeit, Spulenstrom) als **komplexer relativer Fehler** (Anzeige zusätzlich in dB), Hinweis „Float64 nachrechnen“ je Frequenz; die Freigabe einer Frequenz hängt an der Schranke für den komplexen Fehler, nicht am Pegel; die automatische Freigabe wird erst aktiv, wenn der Qualifikationssatz unten bestanden ist (vorher nur Anzeige und Hinweis), und **nur für die Kombination aus Backend und Lösungspfad, die den Qualifikationssatz selbst bestanden hat** (zunächst Metal auf dem Mac mit dem dichten Pfad); jede andere Kombination (z. B. CUDA, der H-Matrix-Pfad aus Schritt 6, die Auslagerung aus Schritt 7, auch auf Metal) bleibt bei Anzeige und Hinweis, bis für genau diese Kombination derselbe Qualifikationssatz ohne falsche Freigabe gelaufen ist; eine Qualifikation des bisherigen Pfads überträgt sich nicht auf einen neu aktivierten Pfad (Gegenbeispiel aus dem Review zu `cb376a4`: Referenz 1 Pa, bisheriger Pfad 1,001 Pa, neuer Pfad 1,025 Pa, Schätzung jeweils 0,1 %, Schranke 1 % → erste Freigabe richtig, zweite falsch bei 2,5 % wahrem Fehler) | C | **Schwelle zuerst:** Die komplexe Freigabeschranke ist **1 %** (vom Besitzer am 27.12.2026 **vor** der Auswertung festgelegt); Nenner, Zähler, Quoten und falsche Freigaben werden nur mit dieser endgültigen Schranke ausgewertet. Eine Auswertung mit einer vorläufigen Schranke ist nur informativ und wird nach der Entscheidung von B vollständig mit der endgültigen Schranke wiederholt, erst diese zählt für die Abnahme (Gegenbeispiel aus dem Review zu `cf4942b`: wahre Fehler 0,4 % und 0,7 %, Schätzungen 0,4 % und 2,1 % → Frequenzquote 1/1 bei Schranke 1 %, aber 1/2 bei Schranke 2 %). Qualifikationssatz h343 (Mac) und 2-kHz-Fixture, **alle** Punkte, Ausgaben und Anregungen (keine Ausnahme außerhalb 20 dB): **keine falsche Freigabe**, d. h. überall geschätzter komplexer relativer Fehler (einschließlich eines festen Sicherheitsaufschlags, falls nötig) ≥ wahrer komplexer Fehler vs. Float64; ein Sicherheitsaufschlag wird auf einem Teil des Satzes bestimmt und auf dem zurückgehaltenen Rest ohne falsche Freigabe bestätigt; **Überschätzung begrenzt:** auf dem zurückgehaltenen Rest werden mindestens **95 %** der Punkte freigegeben, deren wahrer komplexer Fehler unter der halben Freigabeschranke liegt (Entscheidung des Besitzers vom 27.12.2026, siehe „Komplexe Freigabeschranke und Quoten“ unten), **zusätzlich ganze Frequenzen:** Nenner sind die Frequenzen des zurückgehaltenen Rests, bei denen sämtliche erforderlichen Ausgaben, Punkte und Anregungen einen wahren komplexen Fehler unter der halben Freigabeschranke haben; der Nenner wird **allein aus der Referenz** bestimmt; Zähler sind diejenigen davon, die der Indikator vollständig freigibt; ist an einer geeigneten Frequenz ein Indikatorwert nicht berechenbar, bleibt sie im Nenner und zählt als **ausgebliebene Freigabe** (Beispiel: 5 geeignete Frequenzen, eine freigegeben, bei vier je ein Indikatorwert unberechenbar → 1/5 = 20 %, nicht 1/1); fehlt die Referenz, ist die Eignung unbekannt: diese Frequenzen werden getrennt berichtet und weder im Zähler noch im Nenner geführt; ist der Nenner leer, ist die Quote **nicht auswertbar** (keine Abnahme); die Mindestquote auf Frequenzebene beträgt **90 %** (Entscheidung vom 27.12.2026) (eine hohe Punktquote allein genügt nicht: 99,97 % der Punkte können bestehen, während 0 % der Frequenzen freigegeben werden); das Verhältnis geschätzter / wahrer Fehler wird je Ausgabe als Median und Maximum ausgewiesen; ein Fall mit korrektem Betrag und umgekehrter Phase (+1 Pa gegenüber −1 Pa, 0 dB Pegeldifferenz) muss den Hinweis auslösen (Test); je Ausgabe der maximale komplexe relative Fehler; die größten Abweichungen und die Zahl falscher Freigaben bei Resonanzen und Auslöschungen werden getrennt ausgewiesen | 1–2 Tage | 1 |
| 3 | Verfeinerung über die Schätzung steuern (#6) | C | Dump-Konfiguration (`BLAB_COUPLED_DENSE_SPLIT=0`): Fehler < 1e-4 statt 13 %; **Genauigkeit jedes betroffenen Standard-Lösungspfads** (Verfeinerung über die Schätzung gesteuert, wie im Produktivbetrieb aktiviert): eigenständiger Julia-Referenztest (`src/beat_engine/julia_local/tests/split_dense_tests.jl` und 2-kHz-Fixture), komplexe Ausgaben gegen die unabhängig assemblierte dichte Float64-Lösung, je Ausgabe und Anregung größter punktweiser komplexer relativer Fehler; bestanden bei Float64-Pfaden ≤ 1e-4 (feste Regressionsgrenze wie in Schritt 5), beim Float32-Standardpfad nicht größer als auf dem Elternkommit mit derselben Fixture und demselben Pfad gemessen (Wert steht im PR; keine neu erzeugte Baseline) und auf h343 10/20 kHz innerhalb der komplexen Freigabeschranke aus Schritt 2 und der 0,1-/1-dB-Schwelle; die Laufzeitgrenze allein entscheidet nicht (Gegenbeispiel aus dem Review zu `f947600`: gleiche Laufzeit, 0 % bzw. 2 % komplexer Fehler); Standardpfad: Laufzeit +≤ 5 %, gemessen nach `docs/Benchmarking.md` auf jedem betroffenen Lösungspfad (≥ 3 abwechselnde Läufe, Median und Spannweite, Abschnittszeiten); keine Aussage innerhalb der Lauf-zu-Lauf-Streuung | 0,5–1 Tag | 1 |
| 4 | ~~Indikator für den Float32-Assemblierungsfehler (#4)~~ **entfällt** (Entscheidung des Besitzers, 28.12.2026) | – | Kein eigenes Abnahmekriterium mehr. Fehler aus der Float32-Assemblierung werden nur noch empirisch erfasst: über den Qualifikationssatz aus Schritt 2 und die Abnahmen der Schritte 3, 6–8 und 10, die gegen die **unabhängig in Float64 assemblierte** Referenz messen. **Einzige Ausnahme** ist Schritt 8, wenn die dichte Float64-Lösung nicht in den Speicher passt: dort gilt eine validierte Ersatzreferenz mit der kombinierten Schranke e ≤ e_obs + ε_ref·(1 + e_obs) (siehe „Ersatzreferenz“ und „Genauigkeitsmaß“ unten). Eine Schätzung zur Laufzeit, die einen Assemblierungsfehler sieht, gibt es damit nicht (#10 und #25 betreffen diesen Punkt) | – | – |
| 5 | Unabhängige Referenztests für die H-Matrix (Varianten der Fixture, Symmetrie, Interface-Fälle) | G | Tests im Repo in eigenen Dateien von G (nicht in Claudes `tests/fmm_*`, Zuständigkeit nach `docs/COLLABORATION.md`; Zielbranch `hmatrix-dev`, entschieden in #11, umgesetzt mit #17), laufen auf CPU in < 10 min, decken jeden Fix der Reviews ab, einschließlich gekoppelter Druck-/Flussausgaben bei Interferenz und einer Frequenz nahe einer Resonanz; lokale Regressionsgrenze der sechs gekoppelten Ausgaben 1e-4 (größter punktweiser komplexer relativer Fehler gegen dicht Float64) | 1–2 Tage | 1 |
| 6 | H-Matrix-Pfad im Motor hinter einem Schalter (keine dichte BEM-Assemblierung) | C | h343 10/20 kHz, je Ausgabe und Anregung: maximaler komplexer relativer Fehler gegenüber dem dichten Float64-Pfad (dieselbe Schranke, die B vor der Auswertung von Schritt 2 festlegt), zusätzlich ≤ 0,1 dB innerhalb 20 dB; Spitzenspeicher ≤ 35 % der Spitze des **dichten Float64-Pfads** (Bezug entschieden am 28.12.2026; h343 erfüllt das mit 32 %). Unabhängig von dieser Schwelle wird der Speicher des H-Pfads weiter gesenkt (Auftrag des Besitzers vom 28.12. und 30.12.2026; Aufschlüsselung, Plan und Zielwert in #47). Integration in `memory-fork` erst nach bestandenen Tests aus Schritt 5 und mit Schritten 2 und 3 | 1–2 Wochen | 1 (Implementierung parallel zu 2–3); Integration: 2, 3, 5 |
| 7 | GPU-Beschleunigung von H·x und Rekompression; Feldauswertung aus dem H-Pfad | C | **vor dem Bau:** möglichen Gewinn aus gemessenen Abschnittszeiten des H-Pfads (H·x, Rekompression, Transfer- und Startkosten) begrenzen; nur bauen, wenn die Schranke den Aufwand rechtfertigt. **Ein/Aus** der Auslagerung je Backend und Arbeitslast aus einer Kalibrierung, keine auf einer Maschine gemessene Konstante; Nachweis, dass kleinere Modelle (11k, 22k) mit der Kalibrierung nicht langsamer werden, ebenfalls nach `docs/Benchmarking.md` (≥ 3 abwechselnde Läufe mit und ohne Auslagerung, Median und Spannweite, Abschnittszeiten; ein Einzellauf genügt nicht; keine Aussage innerhalb der Lauf-zu-Lauf-Streuung). **Genauigkeit für jede Modellgröße und jedes Backend, auf dem die Kalibrierung die Auslagerung einschaltet** (auch 11k und 22k), gegen die dichte Float64-Referenz: je Ausgabe und Anregung der maximale punktweise komplexe relative Fehler, bestanden nur innerhalb der **komplexen Freigabeschranke aus Schritt 2** und zusätzlich der Freigabeschwelle des Besitzers (0,1 dB / 1 dB, Auswertung unten); relatives L2 und die 30-dB-Maske aus `docs/Benchmarking.md` allein genügen nicht. Die automatische Freigabe für den finalen Pfad (H-Matrix mit Auslagerung) setzt den Qualifikationssatz aus Schritt 2 **auf diesem Pfad** voraus, getrennt für Metal und CUDA. Danach getrennt auf Metal (Mac) und CUDA (gemietete GPU), Ergebnisse nicht übertragbar: 43k-Netz 20 kHz, je Backend Gesamtzeit pro Frequenz ≤ dichter Pfad bei gleicher Genauigkeit, gemessen nach `docs/Benchmarking.md` (≥ 3 abwechselnde Läufe, Median und Spannweite, Abschnittszeiten, Spitzenspeicher, Genauigkeit gegen Referenz); keine Aussage innerhalb der Lauf-zu-Lauf-Streuung. Die CUDA-Messung braucht GPU-Miete (Freigabe durch B) und enthält den Qualifikationssatz aus Schritt 2 auf dem finalen CUDA-Pfad (Voraussetzung für die automatische Freigabe dort); ebenso läuft der Qualifikationssatz auf dem Mac nach Abschluss der Schritte 6 und 7 erneut auf dem finalen Metal-Pfad | ~1 Woche | 6 |
| 8 | Großes Modell (zwei Hörner, sobald STEP vorliegt): Netz, Kosten- und Zeitabschätzung, danach End-to-End-Lauf | C, B | Bericht vor jeder GPU-Miete; nach der Mietfreigabe durch B mindestens ein vollständiger Lauf des Zielmodells (Frequenzen im Bericht festgelegt, mindestens die höchste geforderte) **mit dem finalen Pfad aus Schritt 7** (ein früherer Lauf nach Schritt 6 ist erlaubt, zählt aber nur als Vorlauf und wird nach Abschluss von Schritt 7 wiederholt) und Genauigkeitsbewertung gegen eine Float64-Referenz desselben Netzes: je Ausgabe und Anregung innerhalb der **komplexen Freigabeschranke aus Schritt 2** und der 0,1-/1-dB-Schwelle unten. **Dicht Float64, wenn der Speicher reicht.** Sonst eine **Ersatzreferenz** nach den Regeln unter „Ersatzreferenz“; ohne validierte Fehlerschranke gilt der Lauf nur als Funktionsnachweis, die Genauigkeitsabnahme bleibt offen | 1 Tag + Lauf | 6 (Vorlauf); Abnahme: 7 |
| 9 | VACS-Export der Ergebnisse | G | feste Ergebnis-Fixture: exportierte Werte und Metadaten (Frequenzachse, Einheiten, Reihenfolge) mit festgelegten Toleranzen gegen die Engine-Ausgabe verglichen (Unit-Test); danach vom Besitzer in VACS geöffnet und bestätigt | 2–3 Tage | Formatentscheidung von B in #12 (Implementierung beginnt erst danach) |
| 10 | Port nützlicher Teile von beat-metal-experimental (BumelantPZA, Commit `018f150`, GPL-3.0) in `memory-fork` (#39; freigegeben vom Besitzer am 28.12.2026) | C, G (Review) | Eine Komponente je PR, mit Quellenangabe und Review durch G, Reihenfolge laut #39: pivotisierte Metal-Dichte-LU als Faktor in der FP64-Split-Verfeinerung mit Konvergenzkontrolle (#44); Metal-Multifrontal-FEM-LDLᵀ mit Float64-Probe und Rückfall; danach Singulärreihe, Patch-Assemblierung, Host-Pool, Überlappung der Sweeps. Abnahme je PR auf h343 gegen Float64 bei **2, 10, 14, 15, 16 und 20 kHz** (14–16 kHz wegen der 15-kHz-Abweichung von BME, #39): ≤ 0,1 dB innerhalb 20 dB unter dem Maximum, ≤ 1 dB tiefer, komplexe Schranke 1e-2 (= komplexe Freigabeschranke aus Schritt 2), Speicher gegenüber `memory-fork`; Leistungsaussagen nur nach `docs/Benchmarking.md`. Die unpivotisierte Float32-LU von BME wird nicht übernommen (#39, 15-kHz-Prüfung) | je PR 0,5–2 Tage | 1 |

**Freigabeschwelle für reale Modelle (Entscheidung des Besitzers, 29.11.2026):** Polaren und Frequenzgänge
weichen von der Float64-Referenz innerhalb von 20 dB unter dem Maximum um höchstens **0,1 dB** ab, in tieferen
Nullstellen um höchstens **1 dB**. Diese Schwelle gilt für die Abnahme der Schritte 2, 6–8 und 10, **zusätzlich** zur komplexen
Freigabeschranke aus Schritt 2, die für die Schritte 2, 3 (h343), 6, 7, 8 und 10 je Ausgabe und Anregung ebenfalls eingehalten
sein muss (Gegenbeispiel aus dem Review zu `f947600`: 1 Pa gegenüber 1 Pa mit 60° Phasenversatz → 0 dB Pegeldifferenz, aber
100 % komplexer Fehler).

**Komplexe Freigabeschranke und Quoten (Entscheidung des Besitzers, 27.12.2026):** Der größte punktweise komplexe
relative Fehler je Ausgabe und Anregung gegenüber der Float64-Referenz beträgt höchstens **1 %** (1e-2). Die Schranke gilt
wie vorgeschlagen für Schritt 2, Schritt 3 (h343), Schritt 6, die modellbezogenen Abnahmen in 7 und 8 sowie für jeden
Port-PR aus Schritt 10 (h343 bei 2/10/14/15/16/20 kHz), in 8 mit
Ersatzreferenz als kombinierte Schranke e_obs + ε_ref·(1 + e_obs). Mindestquoten in Schritt 2 auf dem zurückgehaltenen
Rest: **95 %** der geeigneten Punkte und **90 %** der geeigneten Frequenzen werden freigegeben (strenger als die
Vorschläge 90 % / 80 %).

Auswertung (eindeutig, alles aus der Float64-Referenz):
- **Bezugsbereich:** jede Kurve einzeln, d. h. je Anregung eine Polare pro Frequenz (alle Winkel einer Ebene) bzw. ein
  Frequenzgang pro Beobachtungspunkt (alle Frequenzen). `M` = Maximum von |p_ref| über diese Kurve.
- **Maske nur aus der Referenz:** L_ref = 20·log10(|p_ref| / M). Punkte mit L_ref ≥ −20 dB (Grenze eingeschlossen)
  gehören zur 0,1-dB-Klasse, alle anderen zur 1-dB-Klasse. Der Kandidat bestimmt weder M noch die Klasse.
  Beispiel: Referenz −20,05 dB, Kandidat −19,50 dB → 1-dB-Klasse, Abweichung 0,55 dB, bestanden.
- **Abweichung:** ΔL = |20·log10(|p_kand| / |p_ref|)|.
- **Referenz exakt 0 Pa** (dB undefiniert): ausgewiesen wird der absolute Fehler |p_kand − p_ref| in Pa. Der Punkt gehört
  zur 1-dB-Klasse und gilt als bestanden, wenn |p_kand| ≤ 0,01·M (mindestens 40 dB unter dem Maximum); sonst als
  nicht bestanden (Vorschlag C, B kann ändern). Ist M = 0, wird die Kurve nur mit absoluten Fehlern berichtet.
- Die dB-Prüfung ergänzt den komplexen relativen Fehler (unten), ersetzt ihn nicht.

**Ersatzreferenz (Schritt 8, nur wenn die dichte Float64-Lösung nicht in den Speicher passt):**
- **Unabhängigkeit:** nicht aus dem zu prüfenden Pfad abgeleitet (nicht dieselbe H-Matrix-Kompression, nicht dieselbe
  Float32-Assemblierung, nicht dieselbe Rekompression). Zulässig z. B. eine Float64-Lösung mit einem anderen Verfahren
  (dicht out-of-core, FMM mit eigener Genauigkeitssteuerung) oder ein H-Pfad mit deutlich strengerer Toleranz und
  Float64-Assemblierung, sofern dessen Schranke wie folgt validiert ist. Konstruktion und Unabhängigkeit stehen im Bericht.
- **Validierte Fehlerschranke:** je Ausgabe und Anregung eine komplexe relative Schranke ε_ref der Ersatzreferenz
  gegenüber der wahren Float64-Lösung, die **für das Zielsystem selbst gilt** (dessen Netz, Frequenzen, Ausgaben und
  Anregungen) und **unabhängig abgesichert** ist, also auch einen konstanten (systematischen) Fehleranteil erfasst,
  z. B. eine a-posteriori-Schranke aus dem Residuum gegen den **unabhängig in Float64 assemblierten** Operator des
  Zielsystems (zeilenblockweise, out-of-core) zusammen mit einer auf diesem System ermittelten Konditions- bzw.
  Stabilitätsabschätzung. Eine Folge strenger werdender Toleranzen desselben Verfahrens ist **keine Schranke**, sondern nur
  eine Konvergenzdiagnose: Ein gemeinsamer systematischer Fehler bleibt darin unsichtbar (Gegenbeispiel aus dem Review zu
  `f35fe86`: dicht 1 Pa, Folge 1,0201 → 1,020001 → 1,02000001 Pa, letzte Änderung 0,00000099 Pa, wahrer Fehler
  2,000001 %). Ein Fehler, der auf einem kleineren Netz gemessen
  wurde, **überträgt sich nicht** auf das Zielsystem (Gegenbeispiel im Review zu `ffb3600`: auf dem kleinen System
  0,0999 % < ε = 0,1 %, im erweiterten System tatsächlich 0,83 dB statt höchstens 0,0087 dB). Die Dichtrechnung auf dem
  kleineren Netz desselben Typs (beobachteter Fehler ≤ ε_ref bei der höchsten geforderten Frequenz) ist daher nur ein
  **Regressionstest** des Verfahrens, kein Nachweis der Schranke.
- **Kombination:** beobachtete Abweichung e_obs des Kandidaten gegen die Ersatzreferenz; gesicherte Schranke für den
  wahren Fehler (komplex) e ≤ e_obs + ε_ref·(1 + e_obs). In dB: ΔL_wahr ≤ ΔL_obs + 20·log10(1/(1 − ε_ref)) (für ε_ref < 1);
  bestanden nur, wenn die komplexe Schranke e die komplexe Freigabeschranke aus Schritt 2 einhält (Beispiel: e_obs = 0,8 %,
  ε_ref = 0,3 % → e ≤ 1,1024 %; bei einer Schranke von 1 % bleibt die Abnahme offen) **und** die dB-Schranke die Klassengrenze einhält (Beispiel: Ersatz −0,04 dB, Kandidat weitere −0,08 dB →
  beobachtet 0,08 dB, wahr 0,12 dB; mit ε_ref ≥ 0,46 % ergibt die Schranke ≥ 0,12 dB und deckt den Fall ab).
- **Absolute Schranke und Nullwerte:** die validierte Schranke wird je Punkt, Ausgabe und Anregung **absolut** in der
  Einheit der Ausgabe angegeben, η_ref ≥ |p_ersatz − p_wahr| (z. B. Pa); die relative Schranke folgt daraus nur, wo
  |p_ersatz| > η_ref: ε_ref = η_ref / (|p_ersatz| − η_ref). Wo |p_ersatz| ≤ η_ref, kann die wahre Referenz null sein;
  dort gilt allein die absolute Prüfung |p_kand − p_ersatz| + η_ref ≤ absolute Toleranz (für die Nullfall-Regel oben
  0,01·M_min mit M_min = max über die Kurve von (|p_ersatz| − η_ref)). Gegenbeispiel aus dem Review zu `f35fe86`: wahr
  0 Pa, Ersatz 0,003 Pa, Kandidat 0,012 Pa, η_ref = 0,003 Pa → beobachtet 0,009 Pa, gesichert 0,012 Pa > Toleranz
  0,010 Pa → nicht bestanden.
- **Nur eingegrenzte Größen:** Lassen sich M, die Pegelklasse oder der Nullstatus eines Punkts aus der Ersatzreferenz nur
  eingrenzen, gilt ein Punkt nur dann als bestanden, wenn die Prüfung für **alle** mit der Schranke verträglichen
  Referenzen besteht (M zwischen M_min und M_max = max(|p_ersatz| + η_ref), jede verträgliche Klasse, Null und Nicht-Null);
  sonst bleibt die Entscheidung offen (keine Abnahme).
- **Pegelklasse:** M und die Maske werden aus der Ersatzreferenz gebildet; Punkte, deren Klasse innerhalb der Schranke
  ε_ref wechseln könnte (|L_ref + 20 dB| ≤ 20·log10(1/(1 − ε_ref)) + 20·log10(1 + ε_ref)), werden der strengeren
  0,1-dB-Klasse zugeordnet.
- Fehlt eine auf das Zielsystem anwendbare validierte Schranke, wird der Lauf als Funktionsnachweis dokumentiert; die Genauigkeitsabnahme bleibt offen.

Gesamt bis Schritt 7: etwa 3–4 Wochen. Schritt 5 lief parallel bei G, Schritt 9 folgt nach der Entscheidung in #12.

**Genauigkeitsmaß für alle numerischen Abnahmen:** maximaler komplexer relativer Fehler je physikalischer Ausgabe
und Anregung gegenüber der unabhängig assemblierten Float64-Dichtlösung; **einzige Ausnahme** ist Schritt 8, wenn die dichte Float64-Lösung nicht in den Speicher passt: dort gilt die Ersatzreferenz mit validierter Schranke nach den Regeln unter „Ersatzreferenz“ (Kombination e ≤ e_obs + ε_ref·(1 + e_obs), bei möglicher Nullreferenz die absolute Prüfung |p_kand − p_ersatz| + η_ref). Pegelangaben in dB sind nur eine Ergänzung
(+1 Pa und −1 Pa haben 0 dB Pegeldifferenz, aber 200 % komplexen Fehler). Ist die Referenz exakt null, wird der
absolute Fehler mit Einheit angegeben.

**Offen für B:** Reihenfolge der Schritte 2 und 3 (Vorschlag G: 2 und 3 vor der automatischen Freigabe, H-Matrix-Implementierung parallel; die frühere Abhängigkeit von Schritt 4 entfällt mit dessen Streichung);
Regel für Referenz = 0 Pa (Vorschlag oben); VACS-Format (#12).
Entschieden: Tests aus Schritt 5 von G auf `hmatrix-dev` (#11, #17 am 23.11. gemergt); komplexe Freigabeschranke 1 % und Quoten 95 % / 90 % (27.12., siehe oben); Entscheidungen vom 28.12. und 30.12. (unten); Vorrang der H-Matrix-Speicherarbeit (#47) vor dem BME-Port (Schritt 10), 30.12.

**Entscheidungen des Besitzers vom 28.12.2026:**
1. Schritt 6: Das Speicherkriterium bezieht sich auf die Spitze des **dichten Float64-Pfads** (h343: 32 %, bestanden). Der Speicher des H-Pfads soll trotzdem mit allen Mitteln weiter sinken (#47).
2. Schritt 4 (Indikator für den Float32-Assemblierungsfehler) **entfällt**.
3. Das Upstream-Update auf BEAT 0.15.0 (#38) wird auf dem Mac direkt über den Löser validiert (`scripts/benchmark_worker.py` mit einer erfassten h343-Anfrage), ohne Boundary Lab. Der Boundary Lab des Forks wird erst nachgezogen, wenn eine zu 0.15 kompatible Boundary-Lab-Version erscheint.
4. Der Port aus beat-metal-experimental ist freigegeben (Schritt 10).

**Entscheidung des Besitzers vom 30.12.2026:** Oberste Priorität hat die drastische Senkung des Speicherbedarfs des
H-Matrix-Pfads (#47; Ziel: Spitze des feinen Netzes von 101 GB auf ≤ 24 GB auf dem 32-GB-Mac, ohne Genauigkeitsverlust).
Sie geht dem BME-Port (Schritt 10) vor; die Reihenfolge der Port-Komponenten innerhalb von Schritt 10 bleibt wie oben.

## Fragen an ChatGPT

1. Ist die Reihenfolge sinnvoll, insbesondere 2 und 3 vor 6?
2. Sind die Abnahmekriterien messbar und streng genug? Fehlen Fälle (z. B. Resonanzen, schlechte Kondition)?
3. Welche der Aufgaben 5, 9 übernimmst du zuerst? (Schritt 4 entfällt.)
