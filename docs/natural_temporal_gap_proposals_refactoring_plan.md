# Refactoring-Plan für natürliche Temporal-Gap-Vorschläge

## Ziel und Abgrenzung

Im Review-Notebook sollen Baseline- und Kontrollcharts für **jedes leere
Intervall ab 30 Minuten** zwischen zwei aufeinanderfolgenden sichtbaren
Zeitstempeln einen Gap-Vorschlag erhalten. Maßgeblich ist allein die Dauer
des Intervalls. Kürzere Gaps bleiben manuell annotierbar.

Ein Vorschlag bezieht sich auf ein leeres Band über alle **dargestellten**
Fallzeilen hinweg. Ein leerer Bildrand oder eine Pause in einem einzelnen Fall
erfüllt diese Regel nicht. Ob ein visuell erkennbarer Gap etwa eine reguläre
Nachtpause ist, wird durch den Vorschlag nicht entschieden.

Der erste Umfang umfasst `baseline`-Exporte und unmodifizierte
Kontrollvarianten ohne Injektionen. Zusätzliche natürliche Gaps auf Charts
mit Injektionen können später ergänzt werden. Dann brauchen Überschneidungen
mit bereits injizierten Gaps eine explizite Regel für doppelte Vorschläge.

## Ist-Zustand

| Datei | Relevantes Verhalten |
| --- | --- |
| [`src/rendering/proposals.py`](../src/rendering/proposals.py) | `chart_proposals()` liefert nur Kandidaten aus dem Injektionsmanifest. Die frühe Rückgabe überspringt Baselines und Kontrollen. `_restore_saved_view()` rekonstruiert die Ansicht, vergleicht die Ereigniszahl aber immer mit `view.modified`. `_temporal_gap_box()` projiziert injizierte Zeitintervalle auf die Plotfläche. |
| [`src/rendering/views.py`](../src/rendering/views.py) | `EffectiveView.events(role)` liefert die gefilterten Ereignisse der jeweils gerenderten Rolle. Zeit-, Fall- und Aktivitätsfilter werden bereits bei der Rekonstruktion angewendet. |
| [`src/rendering/review.py`](../src/rendering/review.py) | `draft_dataset()` berechnet Vorschläge beim Anlegen und speichert sie in `draft.json`. `open_or_create_draft()` liest einen vorhandenen Draft direkt. `prepare_review()` öffnet die Vorschläge ohne bestätigten Status. |
| [`src/rendering/review_notebook.py`](../src/rendering/review_notebook.py) | Der Editor zeigt für offene Charts Vorschläge. Für bereits geprüfte Charts verwendet er die gespeicherten `instances`. Das vorhandene Feld für Vorschlagshinweise kann die Herkunft anzeigen. |

In den 30 gespeicherten BPIC2012-Reviews lagen 16 manuell annotierte sichtbare
Gaps auf 13 Charts. Keiner dieser 13 Charts hatte einen ursprünglichen
Gap-Vorschlag. Das zeigt, wo automatische Kandidaten Review-Arbeit abnehmen
können. Die alten PNG-Exporte waren zum Analysezeitpunkt im konfigurierten
Train-Ausgabeordner nicht verfügbar. Die Trefferquote gegen diese Annotationen
wurde deshalb nicht gemessen.

## Stufe 1 — Zeitliche Kandidaten bestimmen

**Zu ändern:** `src/rendering/proposals.py` und
`tests/rendering/test_annotation_proposals.py`.

1. Die UTC-Zeitstempel der sichtbaren Punkte über alle dargestellten Fälle
   sortieren und gleiche Zeitstempel zusammenfassen.
2. Jedes benachbarte Paar prüfen. Für `end - start >= pd.Timedelta(minutes=30)`
   das Intervall mit seinen beiden Zeitgrenzen und seiner Dauer ausgeben.
   Die beiden Ereignisse begrenzen die Lücke. Leere Bereiche vor dem ersten
   oder nach dem letzten Punkt ergeben kein Paar.
3. Jedes qualifizierende Intervall separat ausgeben. Bei sichtbaren Punkten
   um 09:00, 09:40, 09:42 und 10:20 entstehen die Vorschläge 09:00–09:40 und
   09:42–10:20. Die Punkte dazwischen trennen die Lücken. Die Dauer anderer
   Abstände hat keinen Einfluss auf einen Vorschlag.

**Abnahme und Tests.** 29:59 Minuten ausschließen und exakt 30 Minuten auch
bei nur zwei sichtbaren Zeitstempeln zulassen. Unsortierte oder doppelte
Zeitstempel, leere Eingaben und Eingaben mit einem einzigen Zeitstempel
prüfen. Mehrere qualifizierende Lücken müssen getrennt ausgegeben werden,
auch wenn nur ein einzelner Punkt sie trennt. Danach die Vorschlagsregel im
[Rendering-Guide](dotted_chart_rendering.md) erklären.

## Stufe 2 — Vorschläge auf die gespeicherten PNGs projizieren

**Zu ändern:** `src/rendering/proposals.py` und
`tests/rendering/test_annotation_proposals.py`.

1. Die frühe Rückgabe in `chart_proposals()` nur für die gewünschten
   Baseline- und Kontrollcharts aufheben, wenn die Funktion aktiviert ist.
   Den vorhandenen Abgleich von PNG und Quellvariante weiterverwenden.
2. Bei `_restore_saved_view()` die Ereigniszahl mit
   `view.events(record["role"])` vergleichen. Für die Detektion nur diesen
   Frame verwenden. Damit kann eine Injektion in der Partneransicht den
   Vorschlag im Baseline-Bild weder erzeugen noch verdecken. Eine fehlende
   oder nicht reproduzierbare Ansicht klar melden. Mit deaktivierten
   Gap-Vorschlägen bleibt der bisherige manuelle Review möglich.
3. Die Projektion der Zeitgrenzen über `PixelGeometry` und `data_to_pixel()`
   wiederverwenden. Eine Box reicht von der linken bis zur rechten
   Zeitgrenze über die Höhe der Plotfläche. Pro qualifizierendem Intervall
   eine gültige Box in Originalpixeln erzeugen. Die Reihenfolge folgt der
   Startzeit. Ein Chart ohne sichtbare Marker, etwa bei `alpha: 0`, hat
   keine sichtbaren Zeitstempel als Grundlage für Vorschläge.
4. Pro Vorschlag eine stabile `proposal_id` aus Chart-ID, Zeitgrenzen und
   Vorschlagsregel ableiten. Die Herkunft als heuristischen Gap-Vorschlag
   und die Dauer im Draft festhalten. Die Box bleibt `bbox_xyxy` in
   Originalpixeln. Ein natürlicher Kandidat braucht keine Injektions-ID.

**Abnahme und Tests.** Baseline und modifizierten Partner mit unterschiedlicher
Ereigniszahl rendern. Je einen Fall- und Aktivitätsfilter prüfen. Eine Box
an den gespeicherten PNG-Koordinaten verifizieren. Einen Chart mit mehr als
zwei qualifizierenden Intervallen und einen Chart mit schmalen, gültigen
Boxen prüfen. Stabile Reihenfolge und unveränderte Injektionsvorschläge
prüfen. Danach Herkunft, Pixelkonvention und Grenzen im Rendering-Guide
dokumentieren.

## Stufe 3 — Draft und Notebook anbinden

**Zu ändern:** `src/rendering/review.py`, `src/rendering/review_notebook.py`,
`notebooks/review_charts.ipynb`,
`tests/rendering/test_annotation_proposals.py` und
`tests/rendering/test_review_notebook.py`.

1. Über `draft_dataset()` und `open_or_create_draft()` eine optionale
   Einstellung für natürliche Gap-Vorschläge durchreichen. Für den ersten
   Einsatz im Notebook ausdrücklich auf BPIC2012-Train-Charts aktivieren.
   Die effektiven Werte und die Regelversion im Draft festhalten, auch wenn
   kein Kandidat gefunden wurde. Die Einstellungen beim Publizieren aus den
   Trainingsdaten heraushalten. `read_review_progress()` muss dafür dieselben
   reinen Vorschlagsfelder beim Abgleich ausnehmen.
2. Kandidaten mit offenem Status in der vorhandenen Boxliste anzeigen. Im
   Hinweisfeld die Herkunft und Dauer nennen. Die bisherigen Aktionen
   `visible`, `partial`, `hard_negative`, `rejected` und **Skip** verwenden.
   Erst die Review-Entscheidung wird als Instanz in `dataset.json` gespeichert.
3. Bestehende Drafts und Reviews weiter öffnen können. Für einen Draft mit
   neuen Vorschlägen dieselben PNGs in einem frischen Draft-Verzeichnis
   verwenden. Über `previous_dataset` die kompatiblen Reviews übernehmen.
   Bereits geprüfte Charts zeigen ihre gespeicherten Annotationen. Neue
   Vorschläge erscheinen auf offenen Charts. Eine Änderung der reinen
   Vorschlagsregel erfordert keine Änderung der Annotationsrichtlinie.

**Abnahme und Tests.** Einen Kandidaten im Widget öffnen, seine Box korrigieren
und speichern. Prüfen, dass ein ungeprüfter Vorschlag kein Trainingsziel
erzeugt, dass ein verworfener Kandidat beim erneuten Öffnen nicht als offen
auftaucht und dass die Review-Übernahme bestehende Boxen bewahrt. Danach
Aktivierung und Umgang mit bestehenden Drafts in der
[Experiment-Anleitung](dotted_chart_experiments.md) beschreiben.

## Stufe 4 — Pilot mit der festen 30-Minuten-Regel

Eine kleine, vorab festgelegte Gruppe BPIC2012-Train-Charts zuerst ohne
und danach mit Vorschlägen prüfen. Den manuellen ersten Pass als Referenz
für übersehene Gaps erfassen. Anzahl gefundener und verworfener Vorschläge,
fehlende sichtbare Gaps, notwendige Boxkorrekturen und die Review-Zeit
dokumentieren. Für den Zeitvergleich den Wiedererkennungseffekt durch
unterschiedliche Reviewer oder vergleichbare, getrennte Teilmengen begrenzen.

Für die reine 30-Minuten-Regel liegt noch keine Messung der Trefferquote
oder Review-Zeit vor. Die verwendete Regel vor einem Einsatz in
BPIC2013-Validation oder BPIC2020-Test festhalten.

**Abnahme und Tests.** Die Vorschlags-, Widget- und Export-Tests gemeinsam
ausführen. Im Smoke-Review müssen die Vorschläge sichtbar sein und im
Original-PNG an der erwarteten Stelle liegen. Mock- und synthetische Tests
bleiben unabhängig von lokalen Forschungsdaten. Pilot-Ergebnisse und die
verwendeten Einstellungen in der Experiment-Anleitung festhalten.
