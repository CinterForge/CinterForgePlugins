import csv
import os
from os.path import dirname, abspath

import os
path = "standard/Pokemon"
for root, d_names, f_names in os.walk(path):
    checklist_path = os.path.join(root,"checklist.csv")
    if os.path.exists(checklist_path):
        os.remove(checklist_path)