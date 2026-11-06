import csv
import os
from os.path import dirname, abspath

import os
path = "standard/Pokemon"
for root, d_names, f_names in os.walk(path):
    # print(root, d_names, f_names)
    if len(f_names) >= 2:
        input_file_name = f_names[0]
        if input_file_name.find(".csv") == -1:
            input_file_name = f_names[1]
            if input_file_name.find(".csv") == -1 and len(f_names) == 3:
                input_file_name = f_names[2]
                if input_file_name.find(".csv") == -1 and len(f_names) == 4:
                    input_file_name = f_names[3]
                else:
                    continue

        checklist_txt_path = os.path.join(root,input_file_name)
        
        if os.path.exists(checklist_txt_path):
            # print(checklist_txt_path)
            with open(checklist_txt_path, 'r') as csv_file:
                reader = csv.reader(csv_file)
                checklist_string = ""
                sub_path = []
                index = 0
                for row in reader:
                    if row[0].split('/')[0].isnumeric():
                        # print(row[0])
                        number = row[0].split('/')[0]
                        name = row[1]
                        checklist_string = checklist_string + number + "," + name + "\n"
            # print(checklist_string)
            
        
            checklist_path = os.path.join(root,"checklist.csv")
            # print(checklist_path)
            if os.path.exists(checklist_path):
                os.remove(checklist_path)
            with open(checklist_path, 'w') as checklist_file:
                checklist_file.write(checklist_string)
                checklist_file.close()

            description_path = os.path.join(root,"description.md")
            # print(description_path)
            
            if os.path.exists(description_path):
                os.remove(description_path)
            with open(description_path, 'w') as description_file:
                description_file.write(input_file_name)
                description_file.close()
        else:
            print(checklist_txt_path)