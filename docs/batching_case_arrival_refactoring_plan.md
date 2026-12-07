# Refactoring-Plan für Batching mit stabilen Fallstarts

## Ziel

Die Variante `synchronize_events` soll die gemeinsame Bearbeitung bereits
eingegangener Fälle modellieren. Jeder Batch darf spätere Ereignisse zeitlich
angleichen. Das erste Ereignis jedes Falls behält seinen Zeitstempel. Dadurch
bleibt die Reihenfolge der Fallstarts für den Batching-Schritt erhalten.

Die Regel soll für neue Injektionen über `batch_small`, andere Presets derselben
Strategie, Python-Aufrufe und Serienpläne gelten. Sie benötigt keinen neuen
CLI-Schalter und keine Änderung der Fallreihenfolge im Renderer.

## Aktueller Ablauf und Ursache

| Komponente | Heutiges Verhalten |
| --- | --- |
| `create_variant()` | Lädt das vorbereitete Parquet mit Provenienz, wählt vollständige Fälle und führt die Rezeptschritte der Reihe nach aus. Jeder Schritt erhält den vollständigen Event-Frame, der aus dem vorherigen Schritt hervorgeht. |
| `select_target_events()` | Filtert nach Event-IDs, Fall-IDs, Aktivitäten und optional einem UTC-Zeitfenster. Dabei können erste Fallereignisse ausgewählt werden. |
| `resolve_batch_target()` | Sortiert alle Ereignisse nach Fall, Zeitstempel und `@@source_row`. Vorgänger und Nachfolger begrenzen das Verschiebungsintervall. Für erste Ereignisse setzt die Logik wegen des fehlenden Vorgängers eine untere technische Zeitgrenze. Ein erster Zeitstempel kann daher vor dem ursprünglichen Fallstart landen. |
| `_feasible_batch_centers()` | Bewertet mögliche Batch-Zentren anhand der Anzahl tatsächlich verschiebbarer, verschiedener Fälle. Anschließend wählt der Resolver höchstens ein Ereignis pro Fall und bestimmt per Seed die neuen Zeitstempel innerhalb des Jitter- und Nachbarintervalls. |
| `synchronize_events()` | Wendet die bereits aufgelösten Zeitstempel an und erstellt die Zielregion. Der Schritt trifft keine eigene Kandidatenauswahl. |
| `validate_variant()` | Spielt die gespeicherten Änderungen rückwärts ab. Es prüft die Ereignisreihenfolge innerhalb jedes Falls, die Zuordnung zum Batch und den Fingerabdruck der Baseline. Ein veränderter Fallstart kann diese Prüfungen heute bestehen. |

Der Renderer sortiert die Zeilen in gepaarten Ansichten nach den **Fallstarts
der Baseline**. Wenn ein erstes Ereignis nach links verschoben wird, bleibt
seine Zeile an der alten Position. Im geprüften BPIC2013-Chart 4 wurden acht
der 26 Batch-Ereignisse vor ihren ursprünglichen Fallstart verschoben. Das
führte zur senkrechten Ausprägung oberhalb der Ankunftsdiagonale. Eine neue
Sortierung könnte diese Ausprägung im Bild verbergen. Die Fallstarts im Log
wären weiterhin verändert.

[Injection Engine](../src/data/pattern_injection/engine.py) ·
[Zeitstempeltransformation](../src/data/pattern_injection/patterns.py) ·
[Fallreihenfolge beim Rendering](dotted_chart_rendering.md#chart-settings-and-density)

## Vertrag für neue Batches

- Das erste Ereignis eines Falls ist der erste Eintrag nach Sortierung über
  `time:timestamp` und `@@source_row`. Maßgeblich sind alle Ereignisse des
  vollständigen ausgewählten Falls **unmittelbar vor dem Batching-Schritt**.
  Das erste sichtbare Ereignis eines Zeitfensters kann mitten im Fall liegen.
- Bei identischen frühesten Zeitstempeln bestimmt `@@source_row` das eine
  geschützte Ereignis. Ein weiteres Ereignis mit demselben Zeitstempel darf
  sich bewegen, wenn es die bestehenden Vorgänger- und Nachfolgergrenzen
  einhält. Ein einzelnes Ereignis in einem Fall ist immer geschützt.
- Die Event-ID und der Zeitstempel des ersten Ereignisses bleiben pro Fall
  gleich. Ein späteres Ereignis darf nicht vor diesem Zeitpunkt landen.
  `min_events`, `num_events`, höchstens ein Ereignis je Fall, UTC-Zeitfenster,
  Seed und Jitter behalten ihre jeweilige Bedeutung.
- In einem kombinierten Rezept gilt die Invariante für den Batching-Schritt.
  Ein früherer `temporal_gap`-Schritt kann Fallstarts bereits verschoben haben.
  Der Batch muss diese zu seinem Beginn vorhandenen Zeitstempel erhalten.

## Stufe 1 — Kandidatenauswahl anpassen

1. In `resolve_batch_target()` die ohnehin benötigte Sortierung des
   vollständigen Frames vorziehen. Aus dieser Ordnung die erste Event-ID pro
   Fall ableiten. Die Vorgänger- und Nachfolgergrenzen weiterhin auf dem
   vollständigen Frame berechnen. Geschützte Ereignisse stehen dort weiterhin
   als Nachbar zur Verfügung.
2. `select_target_events()` für die vorhandenen Ziel- und ID-Filter weiter
   verwenden. Im Batch-Resolver anschließend die geschützten IDs entfernen,
   bevor die Anzahl verfügbarer Fälle, die möglichen Zentren oder die
   Zufallsauswahl berechnet werden. Bei expliziten `event_ids` eine verständliche
   Fehlermeldung ausgeben, sobald eine geschützte ID angefordert wird. Explizite
   Ziele werden weder still gekürzt noch durch andere IDs ersetzt.
3. Kandidatenmangel nach dem Ausschluss als infeasible melden. Ein explizites
   Zentrum/Intervall, `min_events` und die Jittergrenzen bleiben verbindlich.
   Die vorhandene Zentrensuche bekommt nur noch gültige Kandidaten. Die
   eigentliche Zeitstempeltransformation kann unverändert weiterverwendet werden.

**Abnahme und Tests.** In `tests/data/pattern_injection/test_batching.py`
automatische und explizite Auswahl, Ein-Ereignis-Fälle, Zeitfenster mit Start
mitten im Fall, gleiche Zeitstempel, Jitter, `min_events` und Seed-Stabilität
abdecken. Einen synthetischen Fall prüfen, dessen erstes Ereignis die alte
Logik vor eine andere Arrival Time gezogen hätte. Einige bestehende Tests
zielen direkt auf `Start`-Ereignisse. Die positiven Tests für Zentrensuche und
Nanosekunden-Jitter mit späteren beweglichen Ereignissen nachbilden. Die Starts
als Ablehnungsfälle testen. Nach Bestehen der Stufe den Abschnitt zur
Kandidatenauswahl in [der Phase-2-Anleitung](pattern_injection.md) aktualisieren.

## Stufe 2 — Provenienz und Reload absichern

1. Einen eindeutigen Marker für neue Batch-Injektionen aufnehmen, zum Beispiel
   `selection.eligibility_policy = "exclude_first_case_event_v1"`. Der Marker
   beschreibt die Kandidatenauswahl und gehört in die Identität des Batches,
   aus der `variant_id` gebildet wird. Dadurch unterscheidet sich die ID selbst
   dann von einer alten Variante, wenn dieselben Events und Zielzeiten
   herauskommen. Gap-only- und Kontrollvarianten behalten ihre bisherige
   Identitätsberechnung.
2. Bei der rückwärtigen Validierung die geschützten IDs aus dem rekonstruierten
   vollständigen Frame unmittelbar vor dem Batch bestimmen. Bei markierten
   Varianten einen aufgelösten Batch mit einer geschützten ID zurückweisen.
   Die vorhandene Prüfung der Reihenfolge, der exakten Zeitstempel und der
   Change-Records weiterverwenden. Bei fehlendem Marker gilt für bestehende
   Dateien die bisherige Lesevalidierung. Unbekannte Policy-Werte ablehnen.
   Ein zusätzlicher Marker im Manifest genügt für diese Änderung. Die beiden
   Parquet-Schemata brauchen dafür keine neuen Spalten.

**Abnahme und Tests.** In `test_integrity.py` einen neuen Batch über
`save_variant()` und `load_variant()` roundtrippen. Ein manuell veränderter
Batch mit einer geschützten ID muss bei deklarierter neuer Policy fehlschlagen.
Eine Legacy-Variante mit verschobenem Start bleibt lesbar. In `test_batching.py`
einen kombinierten Gap/Batch prüfen, bei dem der Gap einen Fallstart ändert und
der nachfolgende Batch diesen neuen Start beibehält. In `test_variant_ids.py`
die Kennung auf stabile Wiederholung und unterschiedliche alte/neue Identität
prüfen. Danach Manifest-Feld und Legacy-Verhalten in der Phase-2-Anleitung
dokumentieren.

## Stufe 3 — Gezielter Serien- und Rendering-Check

1. Nach den fokussierten Tests je einige Batch- und gemischte Jobs der
   vorhandenen BPIC2012- und BPIC2013-Pläne in einem temporären Verzeichnis
   ausführen. Für jeden Batch die ersten Event-IDs und Zeitstempel vor und
   nach dem Schritt vergleichen. Schwächer besetzte Fenster und Fälle mit
   wenigen Ereignissen einbeziehen. Der normale `--dry-run` zählt geplante
   Exporte, er testet keine Batch-Machbarkeit.
2. Gepaarte Ansichten und Boxvorschläge prüfen. Für Batch-only-Varianten darf
   kein gebündeltes Ereignis vor dem ursprünglichen Start seiner eigenen Zeile
   erscheinen. Das Batch-Band soll visuell überprüfbar bleiben. Wenn ein Job
   zu wenige geeignete Fälle hat, seine Parameter und das Zeitfenster prüfen
   und eine nötige Anpassung am Plan dokumentieren. Die Arrival-Regel bleibt
   dabei verbindlich.
3. Bestehende Logs, Charts und Annotationen als frühere Datensatzversion
   behalten. Falls eine spätere Forschungskohorte korrigierte Charts nutzen
   soll, die Varianten unter neuen Ausgabepfaden erzeugen. Bei verändertem PNG
   den Chart neu reviewen. Kompatible, unveränderte Reviews können über den
   vorhandenen Abgleich übernommen werden. Train-, Validation- und Test-
   Quellgruppen bleiben konsistent. Ganze Serien werden bei Bedarf in einem
   eigenen Generierungslauf erzeugt.

**Abnahme und Tests.** Die Phase-2-Tests unter `tests/data/pattern_injection/`
und die betroffenen Serien-, Rendering- und Vorschlagstests ausführen. Die
lokalen Smoke-Ergebnisse, mögliche Job-Shortfalls und den Übergang zu einer
neuen Datensatzversion in den Nutzungsdokumenten festhalten.
