# Anforderungen – Visual Pattern Detection in Dotted Charts

Diese Spezifikation beschreibt das fachlich erforderliche Verhalten des Forschungsprojekts, unabhängig von früheren Implementierungen. Die README gibt den Projektüberblick; AGENTS.md definiert dauerhafte Arbeitsregeln; [rewrite.md](rewrite.md) regelt ausschließlich die Neuimplementierung.

**Status:** Abgestimmte Anforderungen als Grundlage der Umsetzung, keine Behauptung bereits implementierter Funktionalität.

**Prioritäten:** MUST = erforderlich; SHOULD = bevorzugt, Abweichungen begründen; COULD = optional bei nachgewiesenem Nutzen. Die Akzeptanzkriterien sind unmittelbar in den Anforderungen enthalten. Bei Widersprüchen oder offenen fachlichen Entscheidungen vor Umsetzung nachfragen.

## 1. Forschungsziel und Umfang

Untersucht wird, wie zuverlässig Vision-Language-Models und visuelle Detection-Modelle sichtbare Prozessmuster in Dotted Charts erkennen und lokalisieren.

**MUST:** Review und Auswertung umfassen die Pattern-Klassen `temporal_gap`, `batching`, `cluster` und `outlier`. Verglichen werden Qwen (Zero-Shot, Few-Shot und Fine-Tuning) und ein DINOv3-Detektor mit eingefrorenem Backbone. Die Modelle erhalten saubere Chart-Bilder ohne Ground Truth, Injection-Metadaten oder Review-Overlays. Visuelle Muster sind kein Beweis für operationale Ursachen.

**Nicht-Ziele:** weitere Pattern-Klassen über diese vier hinaus, Training von natürlichsprachlichen Erklärungen, Ursachenanalyse, generische Modellframeworks, eigene Server-/Datenbank-Infrastruktur für Review, eigene Dataset-/Modell-Registries und Schema-Migrationssysteme, automatische Hyperparametersuche, verpflichtende Zweitreviews.

## 2. Architektur und Datenfluss

```mermaid
flowchart TD
    RAW["Event Logs"] --> PREP["Loading & Preprocessing"]
    PREP --> INJ["Pattern Injection"]
    INJ --> RENDER["Rendering & Annotation Proposals"]
    RENDER --> HF["Private Hugging Face Dataset"]
    HF --> REVIEW["Local Gradio Review"]
    REVIEW --> RELEASE["Reviewed Dataset"]
    RELEASE --> TRAIN["Train"]
    RELEASE --> VAL["Validation"]
    RELEASE --> TEST["Test"]
    TRAIN --> DINO["DINOv3 + CNN Head"]
    TRAIN --> QWEN["Qwen LoRA / QLoRA"]
    TRAIN -->|Few-shot examples| BASE["Qwen Zero / Few Shot"]
    VAL -.->|Checkpoint selection| DINO
    VAL -.->|Checkpoint selection| QWEN
    DINO --> INF["Inference"]
    QWEN --> INF
    BASE --> INF
    TEST -->|Images| INF
    INF --> EVAL["Evaluation"]
    TEST -->|Ground truth| EVAL
    DINO -.-> WB["Weights & Biases"]
    QWEN -.-> WB
    INF -.-> WB
    EVAL --> WB
```

**MUST A-01:** Die Pipeline sowie ihre fachlichen Teilbereiche sind unabhängig ausführbar und überprüfbar. Keine eigene Orchestrierungsengine. Modelle teilen nur tatsächlich gemeinsame Datenverträge und Funktionen.

**MUST A-02:** Funktionsorientierter Python-Code mit einfachen Dataclasses und notwendigen Framework-Klassen. Direkte Datenflüsse, möglichst zustandslose Transformationen, relevante Typhinweise, verständliche Namen und Validierung fachlicher Eingaben und Modellvorhersagen an den jeweiligen Grenzen. Native Bibliotheksfunktionen bevorzugen; keine spekulativen Factories, Registries, Wrapper, Klassenhierarchien oder allgemeinen Trainer.

**SHOULD A-03:** Idiomatisches Python verwenden: Context Manager, Comprehensions, Generatoren, Decorators, Closures, enumerate/zip, Unpacking, lambda/key, lru_cache, := und *args/**kwargs nur dort, wo sie tatsächlichen Mehrwert bieten. Vektorisierung bei sinnvoller Datenverarbeitung. Lesbarkeit vor Kürze; keine verpflichtende Verwendung einzelner Sprachmittel.

### Zielstruktur

```text
vlm-for-dotted-charts/
├── src/
│   └── dotted_charts/
│       ├── __init__.py
│       ├── data/
│       │   ├── __init__.py
│       │   ├── event_logs.py
│       │   ├── patterns.py
│       │   ├── generate.py
│       │   └── dataset.py
│       ├── rendering/
│       │   ├── __init__.py
│       │   ├── charts.py
│       │   └── annotations.py
│       ├── review/
│       │   ├── __init__.py
│       │   ├── app.py
│       │   └── annotations.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── dino.py
│       │   ├── qwen.py
│       │   ├── image_space.py
│       │   └── predictions.py
│       ├── evaluation.py
│       └── tracking.py
├── experiments/
│   ├── dino/
│   ├── qwen/
│   ├── series/
│   └── protocol.yaml
├── notebooks/
│   └── evaluation.ipynb
├── tests/
├── docs/
│   ├── requirements.md
│   └── rewrite.md
├── AGENTS.md
├── CLAUDE.md
├── README.md
├── pyproject.toml
├── uv.lock
├── .gitignore
└── makefile
```

Die fachlichen Unterpakete sind gewünscht; konkrete Dateigrenzen sind ein begründbarer Ausgangspunkt, keine starre Vorgabe. Ein Modul muss eine eigene Verantwortung haben. Keine leeren Dateien, Platzhalterklassen oder vorbereiteten Erweiterungspunkte. Reusable Logik verbleibt in src/, CLI- und Job-Einstiegspunkte bleiben dünn. generate.py verbindet Laden, Injection und Rendering für die Datengenerierung; dataset.py verantwortet Datenmodell, Zugriff, Konsolidierung und Release-Prüfung. rendering/annotations.py erzeugt Vorschläge und Overlays, review/annotations.py bearbeitet und prüft Reviews. Gemeinsame fachliche Logik nicht mehrfach definieren.

## 3. Event-Log-Verarbeitung (EL)

- **MUST EL-01 – Laden:** Lokale CSV, XES und XES.GZ sowie HTTP(S)-Downloads unterstützen. Pandas und PM4Py verwenden. Abweichende Quellspalten explizit zuordnen; String-IDs einschließlich führender Nullen unverändert erhalten. Zusätzliche Event-Attribute erhalten.
- **MUST EL-02 – Datenvertrag:** Einfache interne Spalten `case_id`, `activity`, `timestamp`, `event_id`, `source_row`. Vorhandene geeignete Event-IDs bewahren, andernfalls deterministisch aus Quellposition ableiten; Eindeutigkeit im Kontext der Quelle. Bei gleichen Zeitpunkten ursprüngliche Reihenfolge erhalten. Deterministisch nach Case und Zeit sortieren.
- **MUST EL-03 – Zeit:** UTC intern. Aware Timestamps korrekt konvertieren; bei naiven Timestamps explizite Quellzeitzone verlangen. Fehlende, ungültige oder mehrdeutige Pflichtwerte mit verständlichem Fehler ablehnen. Keine stillschweigende Zeilentilgung oder Entfernung fachlich gültiger Duplikate. Bei XES nachweisen, dass der Parser keine implizit falsche Zeitzone vergibt.
- **MUST EL-04 – Quellen:** Raw-Dateien nicht automatisch überschreiben. Downloads müssen vollständig sein, bevor sie als gültige Quelldatei vorliegen. Bei XES.GZ nur das Originalarchiv dauerhaft behalten; Dekompression temporär oder direkt. Quellreferenz, Prüfsumme, Quellprozessgruppe und effektive Parameter erhalten.
- **MUST EL-05 – Verarbeitung:** DataFrame standardmäßig im Speicher; Parquet-Export bei Bedarf ermöglichen. Keine obligatorischen Zwischenexports, separaten Schema-/Storage-Versionen, redundanten Metadaten-Sidecars oder obligatorischen Roundtrip-Prüfungen bei jedem Speichervorgang.

Akzeptanz: CSV und XES mit zusätzlichen Attributen, Zeitzonen, gleichzeitigen und doppelten Events liefern korrekte, stabile Daten; fehlerhafte Pflichtwerte und unvollständige Downloads werden abgelehnt; ein optionaler Export verliert keine benötigten Daten.

## 4. Pattern Injection (PI)

- **MUST PI-01 – Direkte Parameter:** Keine Pattern-Kataloge, Preset-Registries oder eigenen Versionsmechanismen. Einfache geordnete Rezepte erlauben null, eine oder mehrere Injections; vollständige Cases per Seed oder explizit auswählen. Ein optionales halboffenes `case_start_window` filtert nach den ursprünglichen Case-Starts. Ein optionales halboffenes `case_event_window` verlangt mindestens ein ursprüngliches Event im Zeitfenster. Sind beide Filter gesetzt, gelten beide. `case_count` zieht reproduzierbar aus der verbleibenden Menge. Alle Events der ausgewählten Cases bleiben erhalten. Originaler DataFrame bleibt unverändert. Anzahl, Identitäten, Case-, Activity- und sonstige Nicht-Zeitattribute bleiben erhalten.
- **MUST PI-02 – Temporal Gap:** Alle Events ab einem geeigneten internen Cutoff um eine positive Dauer verschieben. Automatische (Seed) oder manuelle Positionierung. Relevante Events vor und nach dem Gap; übrige Zeitpunkte unverändert. Die finale leere Zeitregion beginnt am Zeitstempel des ersten verschobenen Events unmittelbar vor der Verschiebung. Für Replay und Referenzverschiebungen gilt der tatsächliche Transformations-Cutoff.
- **MUST PI-03 – Batching:** Geeignete Zentren automatisch oder manuell bestimmen. Parameter: gewünschte Event-Anzahl, akzeptable Mindestanzahl, Jitter, optionales Zentrum, Seed. Das optionale halboffene `injection_window` begrenzt die Zeitpunkte vor dem Schritt, die Ziele und das Zentrum. Das optionale positive `max_shift` begrenzt die Abweichung vom Zeitpunkt unmittelbar vor dem Batch-Schritt. Manuelle und automatische Zentren erfüllen die konfigurierten Grenzen. Maximal ein geeignetes, verschiebbares Event pro ausgewähltem Case; erste Case-Events bei Batch-Auswahl schützen. Flexible Batch-Größe und zeitlich zulässige Positionen; Reihenfolge innerhalb jedes Cases erhalten. Bei unerreichbarer Mindestgröße den Schritt mit einer verständlichen Fehlermeldung abbrechen. Tatsächliche beteiligte Events und Region zurückgeben.
- **MUST PI-04 – Kombinationen:** Mehrfachänderungen desselben Events und mehrere Patterns zulassen. Regionen aus dem finalen Event Log berechnen bzw. überprüfen. Ein später zerstörtes Pattern darf nicht als gültige Annotation ausgegeben werden. Identische finale Instanzen derselben Klasse zusammenführen und die zugehörigen Schritte erhalten. Batching und Outlier erhalten die zum jeweiligen Schritt gültigen Case-Starts. Unmögliche Kombinationen verständlich melden; keine pauschalen Überlappungsverbote.
- **MUST PI-05 – Ausgabe:** Veränderten DataFrame, finale Regionen, relevante Event-IDs, effektives Rezept/Parameter und Seed für Rendering und Reproduzierbarkeit bereitstellen. Direkter Übergang zum Rendering; optionaler Parquet-Export des veränderten Event Logs, kein obligatorisches Changes-Parquet, keine Variantenhierarchie und keine Rückwärtsrekonstruktion.
- **COULD PI-06:** Dry Run, wenn er einen konkreten Arbeitsablauf vereinfacht.
- **MUST PI-07 – Cluster:** Seedbasiert Timestamps geeigneter Events aus vertikal benachbarten Cases in eine kompakte, räumlich zusammenhängende zweidimensionale Verdichtung verschieben. Einzelne Case-Zeilen dürfen ausfallen. Events dürfen auch von außerhalb des Sichtfensters stammen. Case-Reihenfolge, Case-Starts zum Zeitpunkt des Cluster-Schritts, Reihenfolge innerhalb der Cases und ein gegebenes Chartfenster erhalten. Mindestens sieben visuell unterscheidbare Punkte sind notwendig. Die Mindestanzahl steigt mit der sichtbaren Gesamtpunktdichte unabhängig von der Clusterfläche. Die optionalen Recipe-Parameter `min_points` und `min_cases` sind positive ganzzahlige Untergrenzen für visuell unterscheidbare Punkte und unterschiedliche Cases im sichtbaren Cluster. Für die Punktanzahl gilt die höhere der konfigurierten und der adaptiven Untergrenze. Form und Ausdehnung variieren mit Plotgeometrie, Markergröße und Punktverteilung. Die Verdichtung muss sich von der lokalen und globalen Punktverteilung abheben. Unmögliche Platzierungen mit einer verständlichen Fehlermeldung abbrechen. Dieselben Qualitätskriterien und Untergrenzen auf die finale sichtbare Punktverteilung anwenden. Natürlich vorkommende Cluster werden ausschließlich manuell im Review annotiert.
- **MUST PI-08 – Outlier:** Genau das stabil letzte sichtbare Event eines Cases mit mindestens zwei Events auf seiner Case-Zeile strikt nach vorne verschieben. Das optionale halboffene `injection_window` begrenzt Quelle und Ziel. Intern die zulässige Position mit dem größten euklidischen Abstand zum nächsten anderen sichtbaren Event in Plotpixeln suchen. Die gemeinsamen Achsengrenzen und kompaktierten Case-Zeilen des Vergleichspaars bestimmen die Projektion. Die interne Suche prüft pixelweise Zielpositionen und zulässige Intervallgrenzen auf darstellbaren Ticks. Der Abstand muss mindestens `min_distance_ratio` (endlich und größer als 1) mal dem 95. Perzentil der gegenseitigen Nächste-Nachbar-Abstände der jeweils übrigen sichtbaren Events entsprechen. Untergrenze der Referenz ist ein Markerdurchmesser. Das zu verschiebende Event wird anhand seiner Identität sowohl für die Referenz als auch für den Zielabstand ausgeschlossen. Am Rand zählen Marker mit Agg-Rasterbeitrag. Falls kein internes Ziel genügt, den letzten vor dem Schritt sichtbaren Zeitstempel plus positiven `offset` prüfen. Die Zielposition muss dieselbe Isolationsschwelle erfüllen und im konfigurierten Chartfenster liegen. Automatische Chartgrenzen dürfen für beide Charts gemeinsam mitwachsen. Unmögliche Platzierungen mit einer verständlichen Fehlermeldung abbrechen. Die finale Region muss weiterhin sichtbar, global isoliert und gegenüber dem durch spätere Gaps mitverschobenen Referenzzeitpunkt verzögert sein. Interne Suche, Fallback und finale Validierung verwenden dasselbe Isolationskriterium in der jeweils wirksamen Chartgeometrie. Andere sichtbare Outlier zählen wie die übrigen Events.

Akzeptanz: Seedbasierte und manuelle Injections sind reproduzierbar. Eingabe und Nicht-Zeitattribute bleiben unverändert. Event-Reihenfolgen und tatsächliche Regionen aller vier Klassen stimmen auch nach kombinierten Injections. Cluster variieren in Größe, Form und Position und sind in repräsentativen Trainingscharts visuell als Verdichtung erkennbar.

## 5. Chart Rendering und Vorschläge (CR)

- **MUST CR-01 – Ansichten:** Vollständige Charts und manuell wählbare Zeitfenster; Original und modifizierten Chart vergleichbar darstellen. Gleiche relevante Cases, Case-Reihenfolge (deterministisch aus dem Original, vorzugsweise nach Case-Startzeit), Zeitachsengrenzen, aktivitätsabhängige Farbzuordnung, Auflösung und Layout je Paar. In Renderingausschnitten erhalten nur Cases mit mindestens einem sichtbaren Marker in einem der beiden Charts eine fortlaufend nummerierte Zeile in der gemeinsamen Abbildung. Die relative Reihenfolge aus dem Original bleibt erhalten. UTC-Zeitachse und neutrale Case-Nummern; ursprüngliche Case-IDs ausschließlich intern. Kein automatischer Pattern-Fokus-Modus erforderlich.
- **MUST CR-02 – Darstellung:** Matplotlib, ggf. NumPy/Pillow. Standard 2400 × 1200 Pixel, konfigurierbar. Minimale Style-Parameter (Auflösung, Markergröße, Alpha, Palette; DPI falls benötigt).
- **MUST CR-03 – Koordinaten:** Kanonische Bounding Box `[x_min, y_min, x_max, y_max]` in Original-PNG-Pixeln, Ursprung links oben, positive Fläche, innerhalb des Bildes. Tatsächliche Transformation des finalen Rasters verwenden.
- **MUST CR-04 – Vorschläge:** Direkt aus finalen Regionen und sichtbaren Events ableiten. Gaps: zeitliche Breite und Höhe des relevanten Plotbereichs; Batch: sichtbare beteiligte Marker inklusive Markerradius. Für natürliche und injizierte Outlier die Box auf den Marker zentrieren, Breite und Höhe auf je zwei Markerdurchmesser setzen und am Plotrand abschneiden. Bei abgeschnittenen Markern `clipped` setzen. Ein injizierter Marker ohne Rasterbeitrag erzeugt nur einen Diagnoseeintrag. Abgeschnittene, außerhalb liegende oder kontextarme Vorschläge erkennbar machen.
  Cluster: Vorschlagsbox um sichtbare injizierte Marker mit Markerradius, sofern sie im finalen Chart weiterhin eine gültige Verdichtung bilden. Visuell zugehörige natürliche Marker können bei der manuellen Korrektur aufgenommen werden.
- **MUST CR-05 – Bildausgabe:** Saubere PNGs, Overlays ausschließlich auf Kopien für Review/Evaluation. Relevante Bild- und Generationsinformationen zentral im Dataset ablegen; keine separate umfangreiche Rendering-Sidecar-/View-ID-Hierarchie oder nachträgliche Rekonstruktion vollständiger Rendering-Kontexte für das Review.
- **MUST CR-06 – Optionale Heuristiken:** Natural-Gap-Vorschläge aus benachbarten sichtbaren Zeitpunkten, konfigurierbare Mindestdauer mit Standardwert 30 Minuten. Natural-Outlier-Vorschläge aus Events mit Agg-Rasterbeitrag in Original-, Modified- und Control-Charts. Ein optionaler endlicher `natural_outlier_min_distance_ratio` größer als 1 aktiviert die Suche. Der Abstand zum nächsten anderen sichtbaren Event muss mindestens `max(r * d_ref, 0.05 * min(W, H))` betragen. `r` ist das konfigurierte Verhältnis, `d_ref` die kandidatenbezogene Referenz wie in PI-08 und `W` und `H` sind die Abmessungen der Plotfläche in Pixeln. Der feste Anteil und das effektive Verhältnis stehen in der Generierungsprovenienz. Injizierte Outlier mit Box unterdrücken natürliche Vorschläge für dasselbe Event und bleiben Teil der sichtbaren Vergleichsmenge. Keine Duplikate zu injizierten Gaps. Beide Heuristiken sind standardmäßig aus und liefern unbestätigte Vorschläge.

Akzeptanz: Dimensionen und gepaarte Achsen stimmen, Marker und Boxen entsprechen dem tatsächlichen PNG, Zeitfenster und Clipping werden korrekt berücksichtigt. Clean PNGs enthalten keine Overlays.

## 6. Dataset Management (DS)

- **MUST DS-01 – Speicherung:** Privates Hugging-Face-Dataset-Repository für Bilder, Chart-Daten und veröffentlichte Reviews. JSONL für Chart- und Review-Daten, JSON für feste Splits. GitHub enthält Code, Konfiguration, Dokumentation, eine gemeinsame `reviews/<dataset-id>/reviews.jsonl` je Datensatz und kleine nicht-sensitive Fixtures. Raw-Logs, PNGs, vertrauliche Daten, große Artefakte und Credentials bleiben außerhalb von Git.
- **MUST DS-02 – Datenmodell:** Chart-ID (gleich Sample-ID), optionale Pair-ID, Pfad, Dimensionen, Bildprüfsumme, Rolle (Original/Modified/Control), Quellprozessgruppe, Annotation-Vorschläge mit gültigen Boxen und effektive Generationsprovenance. Notwendige fachliche Objekte: Chart, Chart-Paar, Pattern-Annotation, Review, daraus abgeleiteter Trainingssample und Prediction. Gemeinsamer Annotationsvertrag für bestätigte Annotationen mit Pattern-Klasse, Bounding Box in absoluten XYXY-Originalpixelkoordinaten und Einstufung (`visible`, `partial`, `hard_negative`). Trainingssamples werden aus Chart-Daten, Reviews und Splits abgeleitet und nicht als zusätzliche persistente Manifeste gespeichert. Gemeinsame Informationen nach Möglichkeit nur einmal speichern.
- **MUST DS-03 – Provenance:** Quellidentität und Hash, Seed, ausgewählte Cases, geordnetes Injection-Rezept, effektive Parameter einschließlich angegebener Cluster-Untergrenzen, Outlier-Events über Quellzeilenpositionen, Outlier-Zielzeitpunkte samt Auflösung und Platzierungsart, konfigurierte Auswahl- und Injection-Zeitfenster, Rendering-Zeitfenster, Rendering-Einstellungen und relevanter Git-/Softwarestand müssen nachvollziehbar sein. Git-Commit für Code/Protokoll, konkrete HF-Commit-Revision für Daten, W&B-Referenzen für Experimente. Keine eigene mehrstufige Schema-, Storage-, Annotation- oder Dataset-Versionierung.
  Vollständig unsichtbare Injections bleiben in der Generierungsprovenance nachvollziehbar. Bei Cluster-Schritten werden für jedes verschobene Event Quellzeilenposition und UTC-Zielzeitpunkt mit gemeinsamer Zeitauflösung gespeichert.
- **MUST DS-04 – Splits:** Feste Train/Validation/Test-Splits nach Quellprozessgruppen. Verwandte Logs, Ausschnitte, Varianten und Chart-Paare dürfen nicht über Splits verteilt werden; keine starren Split-Verhältnisse erzwingen. Identische dekodierte RGB-Bilder über Split-Grenzen hinweg erkennen, auch bei unterschiedlicher PNG-Kodierung. Teamweiter Zugriff auf Testcharts ist erlaubt; Split/Protokoll vor finalem Vergleich einfrieren. Testdaten nie für Training, Few-Shot, Prompt-/Hyperparametertuning oder Checkpoint-Auswahl.
- **MUST DS-05 – Release:** IDs, Pfade, Bildhashes, Dimensionen, gültige Pattern-Klassen, Annotationseinstufungen und Boxen in Originalpixelkoordinaten, genau einen gültigen abschließenden Review je Chart sowie vollständige Split-Zuordnungen, Paar- und Quellgruppenkonsistenz prüfen. Neue Trainingsdaten nur aus vollständig aufgelösten freigegebenen Charts ableiten. Original, Modified und Control unabhängig voneinander als Samples übernehmen, sofern der jeweilige Chart aufgenommen wurde. Ausgeschlossene Partner verhindern die Aufnahme eines Charts nicht. Aufgenommene Charts ohne positive Annotationen sind gültige Negativbeispiele. Veröffentlichung muss eine konkrete Datenrevision erzeugen. Folgereleases können dieselbe Kandidatenrevision nutzen und aktualisieren ausschließlich die Review-Datei. Die vollständige Dataset-Validierung ist zentral im Dataset Management angesiedelt und erfolgt vor Freigabe eines Dataset-Stands. Nachgelagerte Module dürfen auf vollständig validierte, unveränderte Releases vertrauen. Veränderte Dataset-Stände müssen vor erneuter Nutzung vollständig validiert werden. Keine redundante vollständige Dataset-Validierung in nachgelagerten Modulen.
- **MUST DS-06 – Zugriff:** Nur autorisierte Daten/Attribute extern speichern; keine Raw-Logs, vertraulichen Attribute, Credentials oder unzulässigen Artefakte automatisch publizieren. Dataset-Zugriff über vorhandene HF-Mechanismen. Kein eigener Benutzer- oder Rechteverwaltungsdienst.

Dataset-Zielstruktur:

```text
images/
charts.jsonl
splits.json
reviews/reviews.jsonl
README.md
```

Für wissenschaftliche Experimente die konkrete veröffentlichte HF-Release-Commit-SHA festhalten. Die Review-Basis verweist auf den Kandidaten. Ein lokaler `local:`-Wert identifiziert diese Kandidatenbasis und kann für unterschiedliche finalisierte Ground-Truth-Stände gleich sein. Rein lokale Releases dienen der Entwicklung, Verhaltenstests und Smoke Tests.

Akzeptanz: Ein veröffentlichter Datensatzstand ist reproduzierbar ladbar. Fehlende oder inkonsistente Reviews, doppelte IDs, falsche Bilder, ungültige Annotationen und Split-Leakage werden vor Freigabe erkannt. Ein vollständig validiertes, unverändertes Release stellt sämtliche datenbezogenen Voraussetzungen für MT-01 bis MT-03 bereit, ohne dass nachgelagerte Module die vollständige Dataset-Validierung wiederholen müssen.

## 7. Human-in-the-loop Review (RV)

- **MUST RV-01 – Lokal:** Gradio auf Loopback ohne öffentliche Share-Links. Original und Modified nebeneinander, Controls einzeln. Chartbezogenen Fortschritt aus gespeicherten Entscheidungen anzeigen. Beim ersten offenen Paar starten und nach Speicherung beim nächsten offenen Paar fortsetzen. Navigation speichert keine Entwürfe und fragt vor dem Verwerfen nach.
- **MUST RV-02 – Bearbeitung:** Gleicher unabhängiger Editor je Chart mit Zoom zum Zeiger, Pan, Reset, einblendbaren Boxen und optional gekoppelter Ansicht. Boxen im Bild oder Dropdown auswählen, durch Ziehen erstellen, verschieben und an Ecken oder Kanten vergrößern. Klasse, Einstufung und Pixelkoordinaten direkt bearbeiten. Escape bricht das Zeichnen ab. Pro Chart mehrere Änderungen rückgängig machen. Farbe kennzeichnet die Klasse. Durchgezogene, gestrichelte und gepunktete Linien kennzeichnen sichtbare, teilweise sichtbare und Hard-Negative-Annotationen. Auswahl und Griffe hervorheben. XYXY in Originalpixeln unabhängig von der Anzeigegröße speichern.
- **MUST RV-03 – Gemeinsamer Review-Pool:** Eine Git-versionierte Review-Datei pro Dataset mit genau einem aktuellen Eintrag pro Chart. Reviewer aus `git config user.name` übernehmen. Teammitglieder können gespeicherte Reviews nachträglich bearbeiten. Beide abschließenden Entscheidungen eines Paars gemeinsam atomar speichern. Je Control genügt eine Entscheidung. Externe Änderungen am aktuellen Paar vor dem Speichern erkennen. Git-Änderungen manuell teilen und Konflikte im Team lösen. Reviewer benötigen Lesezugriff auf die veröffentlichte Kandidatenrevision.
- **MUST RV-04 – Bindung:** Review speichert Chart-ID, Bildhash, Basisrevision, Entscheidung, bestätigte Annotationen, Reviewer und Zeitpunkt. Lokale Basisreferenzen werden aus validierten Chart-Daten und Splits abgeleitet. Auf Hugging Face gilt die konkrete Commit-Revision des Kandidaten. Den SDK-Cache nutzen und bereits heruntergeladene Daten lokal offline laden können. Für die Veröffentlichung den erwarteten Parent prüfen. Review-Änderungen lassen die PNGs unverändert.
- **MUST RV-05 – Semantik:** Pro Chart direkt zwischen offen, aufnehmen und ausschließen wählen. Geänderte Annotationen erfordern eine neue Entscheidung für den Chart. Die Entscheidung eines unveränderten Partners bleibt erhalten. Sichtbare (`visible`) und eindeutig erkennbare teilweise sichtbare (`partial`) Patterns sind positive Instanzen. Hard Negatives (`hard_negative`) sind bestätigte klassenbezogene negative Regionen und keine positiven Zielboxen. Die Einstufungen sind direkt auswählbar und werden in einer gemeinsamen Annotationsliste gespeichert. Jeder aufgenommene Chart ist hinsichtlich aller vier Pattern-Klassen vollständig geprüft. Aufgenommene Charts ohne positive Instanzen sind bestätigte Negativbeispiele für alle vier Klassen und können Hard Negatives enthalten. Eine leere Annotationsliste ist ein gültiges bestätigtes Negativbeispiel. Vollständig unsichtbare oder falsche Vorschläge entfernen. Für die Aufnahme gelten alle verbleibenden Annotationen als bestätigt. Die bestätigten Reviews sind für die Ground Truth maßgeblich, nicht die ursprünglichen Annotation-Vorschläge oder das Injection-Rezept.
- **MUST RV-06 – Unsicherheit:** Unklare tatsächlich vorhandene Patterns nachprüfen oder den Chart ausschließen. Historische Unsicherheit erhalten. Keine automatische Umdeutung, zentrale Sperrinfrastruktur oder Live-Synchronisation.

Akzeptanz: Beide Editoren und die Control-Ansicht verarbeiten Pointer-Eingaben bis zur Speicherung und zum erneuten Laden in Originalpixeln. Die Konsolidierung weist doppelte, inkonsistente und unvollständige Reviews zurück. Aufgenommene Charts stellen unabhängig von ihrer Rolle vollständig bestätigte Ground Truth für alle vier Pattern-Klassen bereit.

## 8. Gemeinsamer Modell- und Trainingsvertrag (MT)

- **MUST MT-01 – Samples:** Gemeinsame modellunabhängige Trainingssamples aus vollständig validierten, freigegebenen Dataset-Releases ableiten. Original, Modified und Control als eigenständige Samples behandeln. Jedes Sample enthält Chart-ID, lokale Bildreferenz, Originalbildabmessungen, Split, Quellprozessgruppe und die bestehende bestätigte Annotationsliste. Positive Zielboxen aus `visible` und `partial` ableiten; Hard Negatives separat aus derselben Annotationsliste ableitbar halten, jedoch nicht als positive Zielboxen verwenden. Vollständig bestätigte negative Charts einschließlich leerer Annotationslisten erhalten. Ausgeschlossene Charts nicht übernehmen. Keine ungeklärten Samples in neuen Trainingsläufen; keine dafür eigens implementierte Ignore-Mask-Infrastruktur notwendig. Split- und Quellgruppenzuordnungen unverändert übernehmen. Bilder erst bei tatsächlichem Zugriff dekodieren (Lazy Loading), den bestehenden HF-Dateicache nutzen und keine eigenen Bildcaches oder redundanten modellspezifischen Trainingsdatensätze erzeugen. Die modellspezifische Aufbereitung erfolgt erst im jeweiligen Modellpfad. Auf die vollständige Dataset-Validierung gemäß DS-05 vertrauen; keine redundante vollständige Validierung. Fehlende oder nicht lesbare lokale Dateien explizit als Fehler behandeln, nicht stillschweigend überspringen.
- **MUST MT-02 – Bildraum:** Originalauflösung als Standard bevorzugen; tatsächliche Modelleingabeauflösung modellspezifisch konfigurieren. Seitenverhältnis bei Resize erhalten, Padding beziehungsweise Letterboxing nur bei Bedarf. Kein Cropping, keine beabsichtigte geometrische Verzerrung und keine automatische hardwareabhängige Auflösungsreduktion. Gemeinsame kleine `ImageTransform`-Dataclass für Originalabmessungen, tatsächliche Resize- und Eingabeabmessungen sowie Padding-Offsets. Skalierungsfaktoren aus der tatsächlichen Resize-Geometrie ableiten und pixelbedingte Rundungsabweichungen berücksichtigen. Gemeinsame korrekte Vorwärts- und Rücktransformation von Bounding Boxes zwischen Originalbild und Modelleingabe. Absolute XYXY-Originalpixelkoordinaten als verbindliches Format für Ground Truth, gespeicherte Predictions und Evaluation. Modellspezifische Koordinatenformate ausschließlich an den jeweiligen Modellschnittstellen konvertieren. Fließkommakoordinaten bei Predictions ohne vorzeitige Rundung erhalten. Native Modellprozessoren für die eigentliche Bildaufbereitung, Normalisierung und Tensor-Konvertierung nutzen. Keine generische Preprocessing-Engine und keine mehrfachen Implementierungen derselben Koordinatenlogik.
- **MUST MT-03 – Predictions:** Gemeinsamer modellunabhängiger Vorhersagedatenvertrag mit Pattern-Klasse, Bounding Box in absoluten XYXY-Originalpixelkoordinaten sowie optionaler Confidence und Erklärung je Instanz. Fehlende Confidence-Werte oder Erklärungen nicht künstlich ergänzen; keine modellübergreifende Kalibrierung der Confidence voraussetzen. Chartbezogener Vorhersagedatenvertrag mit Chart-ID, Liste gültiger Instanzen, technischem Ausgabestatus, optionaler Rohantwort und Fehlerinformation. Geometrisch gültige Bounding Boxes auf die Originalbildgrenzen begrenzen. Unbekannte Pattern-Klassen, nicht endliche oder vertauschte Koordinaten sowie Boxen ohne verbleibende positive Fläche verwerfen und Fehler nachvollziehbar dokumentieren. Keine automatische Reparatur fehlerhafter Geometrien. Verwertbare Instanzen teilweise fehlerhafter Modellantworten erhalten. Technische Ausgabestatus `valid` für vollständig verwertbare Antworten einschließlich gültiger leerer Vorhersagen, `partial` für Antworten mit gültigen und fehlerhaften Instanzen und `invalid` für fehlerhafte Antworten ohne verwertbare Instanzen. Technischen Ausgabestatus von der Review-Einstufung `partial` unterscheiden. Vorhersagen als JSONL mit genau einem Eintrag pro erwartetem Chart speichern; auch fehlgeschlagene Inferenzen explizit mit Fehlerstatus erfassen. Fehlende, unbekannte oder doppelte Chart-IDs bei der Vollständigkeitsprüfung als Fehler behandeln. Keine stillschweigende Ergänzung fehlender Vorhersagen. Gespeicherte Predictions mit konkretem Modelllauf, HF-Revision und Protokoll verknüpfen; gemeinsame Run-Metadaten separat und nur einmal speichern. Erneute Evaluation ohne erneute Inferenz ermöglichen. Rohantworten und Fehler insbesondere für Qwen erhalten.
- **MUST MT-04 – Training:** Konfigurierbare Modell-ID/Revision, Seed, Device, Precision, Auflösung/Pixelbudget, Batch Size, Gradient Accumulation, Learning Rate, Epochen und optionales Step-Limit. Modellabhängige Parameter gezielt ergänzen. Originalbilder ohne zusätzliche geometrische oder photometrische Datenaugmentation verwenden; ausschließlich notwendige modellbedingte Bildtransformationen gemäß MT-02 durchführen. Keine stillschweigende hardwareabhängige Anpassung der konfigurierten Auflösung. Epochenbasiertes Training mit Validierung; besten und letzten Checkpoint lokal speichern (EV-03).
- **SHOULD MT-05 – Implementierung:** DINO und Qwen getrennte direkte Trainingspfade; ggf. PyTorch DataLoader/Loop für DINO und nativer Trainer für Qwen. Einzel-GPU als Standard; native Multi-GPU-Mechanismen erst bei tatsächlichem Bedarf. Keine generische Training- oder Distributed-Engine.

Akzeptanz (MT-01 bis MT-03): Beide Modelle können dieselben bestätigten Samples ohne redundante Dataset-Aufbereitung verwenden. Positive, teilweise sichtbare und negative Annotationen behalten ihre fachliche Bedeutung. Bilddaten werden erst bei Zugriff dekodiert. Vorwärts- und Rücktransformationen sind unter Berücksichtigung der tatsächlichen Rastergeometrie numerisch konsistent. Vorhersagen beider Modelle verwenden denselben Datenvertrag in Originalpixelkoordinaten. Gültige leere, teilweise verwertbare und fehlerhafte Modellantworten bleiben unterscheidbar. Gespeicherte Vorhersagen sind verlustfrei erneut ladbar, und ihre Vollständigkeit ist überprüfbar. Die vollständige Dataset-Validierung wird nicht dupliziert.

Für MT-01 den bestehenden, über den HF-SDK-Cache materialisierten Release-Ordner offline verwenden können. Die Sample-Ableitung greift auf ein bereits validiertes Dataset und dessen lokale Bildreferenzen zu.

## 9. Hardware und Backends (HW)

- **MUST HW-01:** Device `auto`, `cuda`, `mps`, `cpu` konfigurierbar; Precision/Quantisierung getrennt einstellen. Kein stiller Wechsel des Devices, der Precision, Quantisierung oder Trainingsmethode.
- **MUST HW-02:** CUDA-Ziel: DINO Training/Inferenz, Qwen Inferenz, LoRA und 4-Bit-NF4-QLoRA. Apple-Silicon-Ziel: DINO Training/Inferenz, Qwen Inferenz, LoRA und QLoRA über Metal/MPS bzw. einen tatsächlich kompatiblen Apple-Silicon-Backend-Pfad. CPU für kleine Checks und Datenverarbeitung. Hardware-Unterstützung ist erst nach erfolgreicher Verifikation bestätigt.
- **SHOULD HW-03:** Zunächst gemeinsamer PyTorch-/Transformers-/PEFT-Pfad. Falls QLoRA auf Apple Silicon damit nicht realisierbar ist, nach belastbarer Prüfung und Freigabe minimale MLX-LM-/MLX-VLM-Alternative für das konkrete Modell untersuchen. Nicht-NF4-Quantisierung ausdrücklich als andere Versuchsbedingung dokumentieren; keine zweite Trainingspipeline auf Verdacht.
- **MUST HW-04:** Je behaupteter Training-Backend-/Modellbedingung auf tatsächlicher Hardware prüfen: Modell laden, Forward Pass, endlicher Loss, realer Optimizer-Step mit sinnvollen Gradienten nur der vorgesehenen Parameter, Speichern/Laden von Head bzw. Adapter und gültige Inferenz. Laufzeit/Speicher messen (CUDA-VRAM bzw. Apple Unified Memory/MPS). Nicht überprüfbare Hardwarebedingungen offen dokumentieren; keine erfundene Unterstützung.

## 10. DINOv3 (DI)

- **MUST DI-01:** Konfigurierbarer eingefrorener DINOv3-Backbone (geeignete ViT-B/L/H+-Varianten nach Hardware/Verfügbarkeit); trainierbarer CNN-Head. Bewährte fachliche Architektur mit räumlichen Patch-Features, kompaktem CNN-Head mit lokalen Faltungsoperationen, Klassifikation pro Klasse und Boxregression erhalten. Modellarchitektur nicht allein zur Reduzierung der Codegröße verändern. Bestehende fachliche Zielzuordnung pro Klasse zu geeigneten freien Patches erhalten, sofern korrekt.
- **MUST DI-02:** Bevorzugt 2400 × 1200, konfigurierbar. Patchgrößen und Modellvoraussetzungen respektieren, passende Resize/Letterbox/Normalisierung und korrekte Boxtransformationen.
- **MUST DI-03:** Focal Loss für Klassifikation, Smooth L1 für Box-Regression. Hard Negatives als bestätigte negative Lernsignale; zusätzliche Spezial-Losses/Gewichte nur mit experimenteller Begründung.
- **MUST DI-04:** Features standardmäßig zur Laufzeit. Konfigurierbare Confidence Thresholds und klassenbezogene NMS. Originalpixel-Predictions. Trainierten Head mit Modellrevision und Klassenmapping speichern; eingefrorenen Backbone nicht pro Run erneut speichern.
- **COULD DI-05:** Feature-Cache nur bei messbarem Engpass und korrekter Zuordnung zum Backbone, Bild und Preprocessing.

Akzeptanz: Backbone bleibt frozen; korrekte Zielzuordnung und endlicher Loss, Gradient am Head, korrektes Laden des Heads und gültige Predictions aus kleinen Trainings-/Inferenztests.

Mit dem tatsächlich verwendeten DINOv3-Processor an nichtquadratischen Charts prüfen, dass das Seitenverhältnis unter Berücksichtigung der notwendigen nativen Rasteranpassungen erhalten bleibt. Cropping unterbleibt und Padding erfolgt nur bei Bedarf. Die Boxtransformation verwendet die tatsächlich realisierten Rastermaße. Die Bildaufbereitung verursacht keine unbeabsichtigte geometrische Verzerrung.

## 11. Qwen (QW)

- **MUST QW-01:** Bevorzugt `Qwen/Qwen3.5-9B`, Modell-ID und Revision konfigurierbar. Processor/Modellrevision konsistent halten, natives Chat-Template in Training/Inferenz. Transformers + PEFT + TRL bevorzugen; BitsAndBytes für unterstützte Quantisierungsbackends. Unsloth optional bei nachweisbarem Mehrwert für Modell und Hardware.
- **MUST QW-02:** Zero-Shot, Few-Shot, Fine-Tuning und passende Adapter-on/off-Kontrollen. Adaptervergleiche bei gleichem Basismodell/Revisionsstand, Quantisierung, Prompt und übrigen Inferenzparametern. Few-Shot-Beispiele nur aus Train, verwendete IDs und Reihenfolge dokumentieren.
- **MUST QW-03:** Strukturierte JSON-Ausgabe `{"patterns":[{"label":"temporal_gap","bbox_2d":[120,80,260,900]}]}`, bei keinem Pattern `{"patterns":[]}`. Normalisierung 0–1000 bezogen auf tatsächlich verarbeiteten Input; inverse Transformation in Original-PNG-Pixel. Keine erzwungene Erklärung als Trainingsziel, keine erfundenen validen Antworten.
- **MUST QW-04:** Originalauflösung bevorzugen, `max_pixels=2880000` konfigurierbar. Nativen Processor und tatsächliches verarbeitetes Raster verwenden und dokumentieren. Rücktransformation nach Resize und gegebenenfalls Padding gemäß MT-02. Kein Cropping.
- **MUST QW-05:** 4-Bit-NF4-QLoRA (historische Bedingung inkl. Double Quantization) und optionale BF16-LoRA-Bedingung. LoRA Rank, Alpha, Target Modules und ggf. Dropout konfigurierbar; historische Baseline r=8, alpha=16, Sprachmodellprojektionen q_proj/v_proj beibehalten als Experimentkonfiguration. Learning Rate, Compute Precision und Quantisierung konfigurierbar.
- **MUST QW-06:** Korrekter multimodaler Input, konsistentes Chat-Template, korrekte Zuordnung von Prompt und Assistant-Antwort, Assistant-only-Loss und kausale Label-Verschiebung. Nur beabsichtigte Adapterparameter trainieren. Bestehende manuelle Token-/Label-Logik nicht ungeprüft mit nativem Trainer kombinieren. Adapter und zugehörige Basismodell-/Processor-Revision korrekt speichern und laden. Deployment-Hardware gemäß HW prüfen.

Akzeptanz: Positive/negative JSON-Targets, Output-Parsing inklusive Fehlerfällen, Boxtransformationen, tatsächlicher Trainingsschritt mit geeignetem Loss/Gradient und wieder ladbarer Adapter. Native Trainer-Verwendung ersetzt Eigenlogik nur, wenn der multimodale Vertrag erfüllt bleibt.

Mit dem tatsächlich verwendeten Qwen-Processor an nichtquadratischen Charts prüfen, dass das Seitenverhältnis unter Berücksichtigung der notwendigen nativen Rasteranpassungen erhalten bleibt. Cropping unterbleibt und Padding erfolgt nur bei Bedarf. Die Boxtransformation verwendet die tatsächlich realisierten Rastermaße. Die Bildaufbereitung verursacht keine unbeabsichtigte geometrische Verzerrung.

## 12. Evaluation (EV)

- **MUST EV-01 – Chart-Level:** Pro Chart und Klasse die Präsenz mindestens einer positiven Ground-Truth-Instanz beziehungsweise einer gültigen Prediction vergleichen. Je Klasse TP, FP, FN und TN erfassen. Ausschließlich freigegebene Samples des gewählten Splits verwenden. Die Ground Truth umfasst bestätigte `visible`- und `partial`-Annotationen.
- **MUST EV-02 – Instance-Level und Aggregation:** Je Klasse TP, FP und FN bei IoU ≥ 0.50 und separat bei IoU ≥ 0.75 in XYXY-Originalpixeln erfassen. Globales One-to-One-Matching mit SciPy `linear_sum_assignment` pro Chart, Klasse und Schwelle. Zuerst die Anzahl gültiger Matches maximieren, bei gleicher Trefferzahl die Summe ihrer IoU-Werte. Predictions und positive Ground Truth vor der Zuordnung nach XYXY-Koordinaten sortieren und dabei ihre ursprünglichen Referenzen erhalten. Jede Instanz höchstens einmal zuordnen. Doppelte Predictions einzeln bewerten. Confidence und Hard Negatives beeinflussen die positive Zuordnung nicht. Auf beiden Ebenen Precision = TP/(TP+FP), Recall = TP/(TP+FN) und F1 = 2TP/(2TP+FP+FN) pro Klasse berechnen. Micro verwendet die über Klassen summierten Häufigkeiten. Macro mittelt für jede Metrik ausschließlich die definierten Klassenwerte gleichgewichtet. Nenner null ergibt `null`, ebenso ein Macro ohne definierte Werte. Absolute Häufigkeiten, Klassen mit positiver Ground Truth und Anzahl berücksichtigter Klassen je Macro-Metrik ausweisen. Fehlende Klassen anhand der Abdeckung kenntlich machen und weiter auswerten. Metriken ungerundet berechnen.
- **MUST EV-03 – Best Checkpoint:** Höchster ungerundeter Instance-Macro-F1 bei IoU ≥ 0.50 ausschließlich auf Validation. Bei Gleichstand gewinnt der chronologisch früheste Checkpoint. Der Test-Split bleibt der finalen Evaluation vorbehalten. Modul 7 stellt die Metrik bereit. Die Trainingsmodule verwenden sie zur Auswahl und speichern Best und Last.
- **MUST EV-04 – Negativcharts und Hard Negatives:** Pro Klasse die Chart-Level-False-Positive-Rate als FP/(FP+TN) ausweisen. Einen Chart ohne positive Ground Truth in allen Klassen als vollständig negativ werten, auch mit bestätigten Hard-Negative-Regionen. Für diese Charts den Anteil mit mindestens einer gültigen Prediction und die Anzahl der einzelnen False-Positive-Predictions je Klasse ausweisen. Pro Klasse Hard-Negative-Regionen als getroffen zählen, wenn mindestens eine Prediction derselben Klasse, die bei IoU ≥ 0.50 keiner positiven Instanz zugeordnet wurde, mit der Region IoU ≥ 0.50 erreicht. Jede Region höchstens einmal zählen. Treffer ändern die regulären Metriken nicht. Für alle diagnostischen Raten Zähler, Nenner und Anteil ausweisen. Nenner null ergibt `null`.
- **MUST EV-05 – Baselines:** Always Positive sagt jede Klasse auf jedem Chart voraus. Always Negative sagt keine Klasse voraus. Beide verwenden dieselben Chart-Level-Metriken und Aggregationsregeln. Baselines erzeugen ausschließlich Chart-Level-Ergebnisse.
- **MUST EV-06 – Vollständigkeit und Status:** Gleiche eindeutige freigegebene Sample-IDs und dasselbe Protokoll für vergleichbare Runs verwenden. Bei gespeicherten Runs Dataset-Revision, Split und erwartete Chart-IDs auf Konsistenz prüfen. Fehlende, unbekannte oder doppelte Prediction-IDs als Fehler behandeln. Alle erwarteten Charts bewerten. `valid` umfasst auch gültige leere Predictions. Bei `partial` die gültigen Instanzen werten und `invalid` als leer werten. Anzahl und Anteil aller Status separat ausweisen. Ungültige Antworten können auf Negativcharts TN ergeben. Die technischen Statusquoten gemeinsam mit den fachlichen Metriken interpretieren. Die Fehlerdetails bleiben in `predictions.jsonl` nachvollziehbar.
- **MUST EV-07 – Artefakte und Analyse:** In-Memory-Evaluation und erneute Auswertung gespeicherter Predictions nutzen dieselbe Berechnung ohne Bildzugriff oder Modellinferenz. `metrics.json` enthält die aggregierten Ergebnisse, die Run-Zuordnung und `protocol_ref` aus den Run-Metadaten. `matches.jsonl` enthält je Chart Status, Chart-Level-Ergebnisse, zugeordnete Instanzen mit IoU, nicht zugeordnete Instanzen und getroffene Hard-Negative-Regionen. Stabile Indizes referenzieren die vorhandenen Records. Beide Dateien deterministisch als gültiges JSON beziehungsweise JSONL neben `run.json` und `predictions.jsonl` speichern. `metrics.json` zuletzt veröffentlichen und darin unter `matches_sha256` die SHA-256-Prüfsumme der geschriebenen Bytes von `matches.jsonl` speichern. Ein Artefaktpaar gilt als vollständig, wenn beide Dateien vorliegen und die Prüfsumme übereinstimmt. Qualitative Analysen und Overlays auf Bildkopien können später bei Bedarf auf den gespeicherten Details aufbauen, etwa in einem Notebook.

Akzeptanz: Synthetische Fälle prüfen alle TP/FP/FN/TN-Varianten, beide IoU-Grenzen, die lexikografische Zuordnung, undefinierte Metriken, beide Baselines und die Negativ- und Statusauswertung. Direkte und gespeicherte Auswertung stimmen überein. Vorhandene historische Artefakte bleiben für eine erneute Auswertung erhalten.

## 13. Experiment Tracking und Konfiguration (EX)

- **MUST EX-01:** Weights & Biases statt MLflow, gemeinsames privates Projekt. Native Trainer-Anbindung und direkte SDK-Aufrufe, kleines tracking.py nur für gemeinsam benötigte Funktionalität. Kein eigener Tracking-Client, keine alternative Experimentdatenbank oder zusätzliche Registry.
- **MUST EX-02:** Separate verknüpfte Runs für Training, Inferenz, Evaluation, z. B. über Gruppen/Run-/Artefakt-Referenzen. Gespeicherte Predictions unabhängig evaluierbar.
- **MUST EX-03:** Effektive Konfiguration und Provenance: Modellansatz, Modell/Processor/Revision, Trainingsmethode, Quantisierung, Git-Commit, HF-Dataset-Commit, Split, Seed, Prompt, Few-Shot-Konfiguration und -IDs in verwendeter Reihenfolge, ursprüngliche und effektive Rastergröße, relevante Hyperparameter, Hardware/Device/Backend, Precision, Batch/Accumulation/effective Batch Size, Laufzeit, Speichermetriken, relevante Softwareversionen und Evaluationsprotokoll. Training Loss, Validation Loss (sofern verfügbar), LR, relevante Validierungsmetriken einschließlich primärem Macro-F1 loggen; bei Evaluation sämtliche EV-Metriken und Anzahl gültiger/ungültiger Modellantworten.
- **MUST EX-04:** Best/Last Checkpoints, Run-Konfigurationen, Predictions und Evaluation lokal erhalten; ausgewählte Heads, Adapter, Predictions, Reports/Visualisierungen in W&B als Artefakte. Keine automatische Publikation von Raw-Logs, vollständigen Basisgewichten, redundanten HF-Daten, allen Zwischencheckpoints oder Geheimnissen.
- **MUST EX-05:** Konfigurierbare Modi online/offline/disabled. Offline später synchronisierbar, disabled ohne Verlust fachlicher Funktionalität. Tracking-Fehler sichtbar machen, lokale Ergebnisse erhalten. Kosten/Account-Limits vor tatsächlichen Uploads prüfen.
- **SHOULD EX-06:** Flache verständliche Konfigurationen in experiments/dino, experiments/qwen, experiments/series und protocol.yaml, z. B. Baseline, Zero-/Few-Shot, QLoRA/LoRA. CLI-Overrides nur bei Bedarf, effektive Werte speichern. Keine Konfigurationsvererbung, dynamische Plugin-Registrierung oder konkurrierenden Quellebenen.

Akzeptanz: Training, Inferenz und erneute Evaluation sind anhand konkreter Revisionen und persistierter Ergebnisse nachvollziehbar. Reproduzierbarkeit bedeutet nachvollziehbare und vergleichbare Versuchsbedingungen, nicht bitgenau gleiche Trainingsergebnisse über Geräte und numerische Backends hinweg. Offline und deaktiviertes Tracking benötigen keine Remote-Verbindung; Tests verwenden kleine lokale Daten bzw. Mocks. Online-Veröffentlichung nur mit Autorisierung.

## 14. Historische Forschungsergebnisse (HI)

**MUST HI-01:** Soweit verfügbar, historische PNGs, Annotationen inklusive Unsicherheit, Split-Zuordnungen, Reviews, Predictions, Heads, Adapter, Konfigurationen und Evaluationsergebnisse bewahren. Frühere Zero-Shot, Few-Shot, DINO, QLoRA- und Adapter-off-Bedingungen bleiben nachvollziehbar. Einmalige Konvertierung zulässig, keine permanente Legacy-API oder zusätzliche Migrationsebene. Alte PNGs müssen nicht bitgenau neu erzeugbar sein; Originalartefakte plus erneute Auswertung genügen. Neue Daten müssen reproduzierbar erzeugbar sein.

**MUST HI-02:** Fehlende historische Artefakte als Einschränkung dokumentieren. Lokale Daten anderer Rechner nicht als verfügbar voraussetzen. Keine automatischen Löschungen, Umdeutungen unsicherer Labels oder Überschreiben der einzigen Kopie.

## 15. Entwicklung, Abhängigkeiten und Qualität (QA)

- **MUST QA-01:** Python/uv mit pyproject.toml und uv.lock; Python 3.13 als gewählte Entwicklungsbasis. Nutzung auf Apple Silicon und CUDA-Umgebungen einschließlich geeigneter universitärer GPU-Cluster, ggf. Kaggle; dieselben fachlichen Einstiegspunkte. Tatsächlich kompatible Abhängigkeiten prüfen; neue Pakete nur bei fachlichem Nutzen, nicht benötigte entfernen. Bei Bedarf Entwicklungs-, Review-, Trainings- und plattformspezifische Abhängigkeiten getrennt halten.
- **SHOULD QA-02:** Pandas, PM4Py, NumPy, Matplotlib, Pillow, PyArrow bei Parquet, Requests bzw. geeignete vorhandene Download-Bibliothek, HF Hub/Datasets bei Bedarf, Gradio, PyTorch, Transformers, PEFT, TRL, unterstützte Quantisierung, SciPy und W&B. pytest/Ruff für Entwicklung. Kein zweiter Dependency-Manager oder duplizierte Paketliste.
- **MUST QA-03:** Relevante verhaltensorientierte Tests für EL, PI, CR, DS, RV, MT, HW, DI, QW, EV und EX. Normale Suite klein, deterministisch, offline, CPU-fähig; echte Modell-/Hardware- und Integrationstests separat. Keine großen Modell-Downloads, Veränderungen externer Services oder langen Trainingsläufe in normalen Tests. make check führt die vereinbarten nicht-mutierenden Tests/Lint-/Formatprüfungen aus, sobald eingerichtet.
- **MUST QA-04:** Keine Behauptung erfolgreich ausgeführter Tests oder verfügbarer Backends ohne Nachweis. Befehle und Schnittstellen dokumentieren, wenn sie tatsächlich existieren. Kleine nicht-sensitive Fixtures dürfen getrackt werden; andere Daten/Artefakte nicht.
- **MUST QA-05:** Kein Weglassen wissenschaftlich notwendiger Tests oder Schutzmechanismen zur Reduktion der Codegröße. Vermeide mehrfaches Validieren derselben intern bereits garantierten Eigenschaft, nicht die fachlich erforderlichen Prüfungen.

## 16. Übergreifende Abnahme

Alle MUST-Anforderungen werden erfüllt oder eine konkrete Abweichung wird ausdrücklich durch den Projektverantwortlichen akzeptiert. SHOULD-Abweichungen werden begründet; COULD-Funktionen sind keine Pflicht.

Abgenommen wird eine funktionierende End-to-End-Pipeline mit überprüften Datenverträgen, verwendbaren Review-Ergebnissen, reproduzierbarer Modellkonfiguration und konsistenter Evaluation. Die Dokumentation muss für alle Teammitglieder verständlich sein; die praktische Nutzbarkeit und die Hardware-Tests müssen nachvollziehbar bestätigt sein; nicht verfügbare Hardware oder historische Daten werden als Einschränkung aufgeführt.

