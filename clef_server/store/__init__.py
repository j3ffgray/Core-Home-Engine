"""Content store: artifacts made of typed records, kept in SQLite and embedded with EmbeddingGemma 2.

Data model
----------
* An **artifact** is one upload: everything that arrived together (some text, three photos, a
  video...). It is the stable id the records hang off. Once committed it never changes.
* A **record** is one piece of an artifact, stored by kind: ``text``, ``image``, ``audio``,
  ``video``, ``video_frame`` (stills pulled from a video), or ``file`` for anything else (PDF
  and others, stored now and embeddable later). Small text lives in the row; everything else is
  a file under the store folder, referenced by path and served over HTTP. Every record carries
  its own embedding.
* **Revisions**: changing a committed artifact creates a new artifact whose ``parent_id`` is the
  old one (``parent_id`` is empty for a fresh upload). New and modified records are new rows;
  records that didn't change are shared with the parent through ``artifact_records`` rather
  than copied, so any two versions can be diffed and every earlier version stays intact.
"""
