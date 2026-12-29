"""Colours for the data charts, matching the plates."""
from plate import C as _P

THEMES = {"": dict(bg=_P["bg"], ink=_P["ink"], sub=_P["sub"], line="#4a4438", soft=_P["panel"], enc="#4d9ff0", pred="#f57f3e", tgt="#2fbf9c",
                   llm="#9f8ff0", bad="#ee6464", good="#86c94e", warn=_P["warn"], enc_bg="#12283f", pred_bg="#3a2113")}
