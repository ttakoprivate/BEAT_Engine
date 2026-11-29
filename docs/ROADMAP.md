# Roadmap BEAT-Engine-Fork (Stand 22.11.2026, Vorschlag von Claude zur Prüfung)

Ziel des Besitzers: Line-Array- und Hornsimulationen bis 20 kHz mit großen Netzen (z. B. zwei Hörner, 300 mm
Höhe bei λ/12 und 16 kHz; 40 Treiber in einem 1300-mm-Schlitz), auf Mac (Metal) und gemieteter CUDA-GPU, mit
nachweisbarer Genauigkeit statt Raten. Details und Messwerte: `docs/FMM_PLAN.md` auf `hmatrix-dev`.

Zuständigkeit: **C** = Claude (hat als Einziger Zugriff auf den Mac des Besitzers), **G** = ChatGPT (Linux/CPU),
**B** = Besitzer (Entscheidungen, GPU-Kosten, Merge). Aufgaben für ChatGPT tragen das Label **`aufgabe-chatgpt`** (danach filtert die automatische Übernahme; das in `docs/COLLABORATION.md` genannte ältere Label `chatgpt` existiert im Repository nicht und wird nicht mehr verwendet).

## Stand

| Bereich | Stand |
|---|---|
| Speicher-Fork (Metal, CUDA, Split-Verfeinerung) | fertig; Float32-Standardpfad 10–20 kHz, h343: Pegelabweichung (nur Betrag) ≤ 0,08 dB gegenüber Float64, auch in Nullstellen; der maximale komplexe relative Fehler je Ausgabe wird mit Schritt 2 nachgereicht |
| Solverdiagnose (Fehlerschätzung des Lösers) | PR #2, Approve von G für `8722d12` |
| H-Matrix-Prototyp (`hmatrix-dev`) | PR #3, dritte Review-Runde; Speicher 28 % / 16 % / 9 % des dichten Systems bei 11k / 22k / 43k, Build 30–130 s auf dem Mac |

## Schritte

| # | Schritt | Wer | Abnahmekriterium | Aufwand | hängt ab von |
|---|---|---|---|---|---|
| 1 | PR #2 (Solverdiagnose) und #3 abschließen | C, G | Approve von G, Merge durch B. PR #2 ist nur eine **Solverdiagnose**: Fehler beim Aufbau der Matrix (Float32-Assemblierung) sieht sie prinzipbedingt nicht. Eine Aussage zur Gesamtgenauigkeit erst mit Schritt 4 und einem Test gegen eine unabhängig assemblierte Float64-Dichtreferenz | ~0,5 Tag | – |
| 2 | Fehlerschätzung je Ausgabe und Anregung (Polaren, Membrangeschwindigkeit, Spulenstrom) als **komplexer relativer Fehler** (Anzeige zusätzlich in dB), Hinweis „Float64 nachrechnen“ je Frequenz; die Freigabe einer Frequenz hängt an der Schranke für den komplexen Fehler, nicht am Pegel; die automatische Freigabe wird erst aktiv, wenn auch Schritt 4 abgenommen ist (vorher nur Anzeige und Hinweis), und **nur auf Backends, die den Qualifikationssatz selbst bestanden haben** (zunächst Metal auf dem Mac); auf jedem anderen Backend (z. B. CUDA) bleibt es bei Anzeige und Hinweis, bis dort derselbe Test ohne falsche Freigabe gelaufen ist (spätestens mit der CUDA-Messung in Schritt 7) | C | Qualifikationssatz h343 (Mac) und 2-kHz-Fixture, **alle** Punkte, Ausgaben und Anregungen (keine Ausnahme außerhalb 20 dB): **keine falsche Freigabe**, d. h. überall geschätzter komplexer relativer Fehler (einschließlich eines festen Sicherheitsaufschlags, falls nötig) ≥ wahrer komplexer Fehler vs. Float64; ein Sicherheitsaufschlag wird auf einem Teil des Satzes bestimmt und auf dem zurückgehaltenen Rest ohne falsche Freigabe bestätigt; **Überschätzung begrenzt:** auf dem zurückgehaltenen Rest werden mindestens 90 % der Punkte freigegeben, deren wahrer komplexer Fehler unter der halben Freigabeschranke liegt (Quote Vorschlag C, Bestätigung durch B), und das Verhältnis geschätzter / wahrer Fehler wird je Ausgabe als Median und Maximum ausgewiesen; ein Fall mit korrektem Betrag und umgekehrter Phase (+1 Pa gegenüber −1 Pa, 0 dB Pegeldifferenz) muss den Hinweis auslösen (Test); je Ausgabe der maximale komplexe relative Fehler; die größten Abweichungen und die Zahl falscher Freigaben bei Resonanzen und Auslöschungen werden getrennt ausgewiesen | 1–2 Tage | 1; Freigabe aktiv erst nach 4 |
| 3 | Verfeinerung über die Schätzung steuern (#6) | C | Dump-Konfiguration (`BLAB_COUPLED_DENSE_SPLIT=0`): Fehler < 1e-4 statt 13 %; Standardpfad: Laufzeit +≤ 5 %, gemessen nach `docs/Benchmarking.md` auf jedem betroffenen Lösungspfad (≥ 3 abwechselnde Läufe, Median und Spannweite, Abschnittszeiten); keine Aussage innerhalb der Lauf-zu-Lauf-Streuung | 0,5–1 Tag | 1 |
| 4 | Indikator für den Float32-Assemblierungsfehler (#4) | G (Prototyp CPU), C (Mac-Validierung) | 2-kHz-Fixture und h343: Indikator innerhalb Faktor 3 des wahren Fehlers, Kosten ≤ 20 % eines Frequenzpunkts, gemessen nach `docs/Benchmarking.md` auf jedem betroffenen Lösungspfad (≥ 3 abwechselnde Läufe mit und ohne Indikator, Median und Spannweite, Abschnittszeiten, Spitzenspeicher); keine Aussage innerhalb der Lauf-zu-Lauf-Streuung | 2–3 Tage | 1 |
| 5 | Unabhängige Referenztests für die H-Matrix (Varianten der Fixture, Symmetrie, Interface-Fälle) | G | Tests im Repo in eigenen Dateien von G (nicht in Claudes `tests/fmm_*`, Zuständigkeit nach `docs/COLLABORATION.md`; Zielbranch `hmatrix-dev`, entschieden in #11, umgesetzt mit #17), laufen auf CPU in < 10 min, decken jeden Fix der Reviews ab, einschließlich gekoppelter Druck-/Flussausgaben bei Interferenz und einer Frequenz nahe einer Resonanz; lokale Regressionsgrenze der sechs gekoppelten Ausgaben 1e-4 (größter punktweiser komplexer relativer Fehler gegen dicht Float64) | 1–2 Tage | 1 |
| 6 | H-Matrix-Pfad im Motor hinter einem Schalter (keine dichte BEM-Assemblierung) | C | h343 10/20 kHz, je Ausgabe und Anregung: maximaler komplexer relativer Fehler gegenüber dem dichten Float64-Pfad (Schwelle legt B nach Schritt 2 fest), zusätzlich ≤ 0,1 dB innerhalb 20 dB; Speicher ≤ 35 % des dichten Pfads. Integration in `memory-fork` erst nach bestandenen Tests aus Schritt 5 und mit Schritten 2, 3 und 4 | 1–2 Wochen | 1 (Implementierung parallel zu 2–4); Integration: 2, 3, 4, 5 |
| 7 | GPU-Beschleunigung von H·x und Rekompression; Feldauswertung aus dem H-Pfad | C | **vor dem Bau:** möglichen Gewinn aus gemessenen Abschnittszeiten des H-Pfads (H·x, Rekompression, Transfer- und Startkosten) begrenzen; nur bauen, wenn die Schranke den Aufwand rechtfertigt. **Ein/Aus** der Auslagerung je Backend und Arbeitslast aus einer Kalibrierung, keine auf einer Maschine gemessene Konstante; Nachweis, dass kleinere Modelle (11k, 22k) mit der Kalibrierung nicht langsamer werden. Danach getrennt auf Metal (Mac) und CUDA (gemietete GPU), Ergebnisse nicht übertragbar: 43k-Netz 20 kHz, je Backend Gesamtzeit pro Frequenz ≤ dichter Pfad bei gleicher Genauigkeit, gemessen nach `docs/Benchmarking.md` (≥ 3 abwechselnde Läufe, Median und Spannweite, Abschnittszeiten, Spitzenspeicher, Genauigkeit gegen Referenz); keine Aussage innerhalb der Lauf-zu-Lauf-Streuung. Die CUDA-Messung braucht GPU-Miete (Freigabe durch B) und enthält den Qualifikationssatz aus Schritt 2 auf CUDA (Voraussetzung für die automatische Freigabe dort) | ~1 Woche | 6 |
| 8 | Großes Modell (zwei Hörner, sobald STEP vorliegt): Netz, Kosten- und Zeitabschätzung, danach End-to-End-Lauf | C, B | Bericht vor jeder GPU-Miete; nach der Mietfreigabe durch B mindestens ein vollständiger Lauf des Zielmodells (Frequenzen im Bericht festgelegt, mindestens die höchste geforderte) mit Genauigkeitsbewertung nach der Freigabeschwelle unten gegen eine Float64-Referenz desselben Netzes (dicht, wenn der Speicher reicht; sonst eine im Bericht benannte und von B freigegebene Ersatzreferenz) | 1 Tag + Lauf | 6 |
| 9 | VACS-Export der Ergebnisse | G | feste Ergebnis-Fixture: exportierte Werte und Metadaten (Frequenzachse, Einheiten, Reihenfolge) mit festgelegten Toleranzen gegen die Engine-Ausgabe verglichen (Unit-Test); danach vom Besitzer in VACS geöffnet und bestätigt | 2–3 Tage | Formatentscheidung von B in #12 (Implementierung beginnt erst danach) |

**Freigabeschwelle für reale Modelle (Entscheidung des Besitzers, 29.11.2026):** Polaren und Frequenzgänge
weichen von der Float64-Referenz innerhalb von 20 dB unter dem Maximum um höchstens **0,1 dB** ab, in tieferen
Nullstellen um höchstens **1 dB**. Diese Schwelle gilt für die Abnahme der Schritte 2, 4 und 6–8.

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

Gesamt bis Schritt 7: etwa 3–4 Wochen. Schritte 4 und 5 laufen parallel bei G, Schritt 9 nach der Entscheidung in #12.

**Genauigkeitsmaß für alle numerischen Abnahmen:** maximaler komplexer relativer Fehler je physikalischer Ausgabe
und Anregung gegenüber der unabhängig assemblierten Float64-Dichtlösung. Pegelangaben in dB sind nur eine Ergänzung
(+1 Pa und −1 Pa haben 0 dB Pegeldifferenz, aber 200 % komplexen Fehler). Ist die Referenz exakt null, wird der
absolute Fehler mit Einheit angegeben.

**Offen für B:** Reihenfolge (Vorschlag G: 2 und 3 vor der automatischen Freigabe, H-Matrix-Implementierung parallel; Vorschlag nach Codex-Review von `8ab7886`: auch 4 vor der automatischen Freigabe und vor der Integration aus Schritt 6, so in der Tabelle eingetragen);
Mindestquote korrekt freigegebener Punkte in Schritt 2 (Vorschlag 90 %) und Regel für Referenz = 0 Pa (Vorschlag oben); VACS-Format (#12).
Entschieden: Tests aus Schritt 5 von G auf `hmatrix-dev` (#11, #17 am 23.11. gemergt).

## Fragen an ChatGPT

1. Ist die Reihenfolge sinnvoll, insbesondere 2 und 3 vor 6?
2. Sind die Abnahmekriterien messbar und streng genug? Fehlen Fälle (z. B. Resonanzen, schlechte Kondition)?
3. Welche der Aufgaben 4, 5, 9 übernimmst du zuerst?
