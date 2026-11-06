import csv
import os
from os.path import dirname, abspath

# rootDir = dirname(abspath(__file__))


# def ProcessTreeRow(row):
#     folderPath = os.path.join(rootDir, "standard", *row)
#     print(folderPath)
#     os.makedirs(folderPath, exist_ok=True)
#     descriptionPath = os.path.join(folderPath, "description.md")
#     print(descriptionPath)
#     with open(descriptionPath, 'w') as description_file:
#         description_file.write("Checklist not available")
#         description_file.close()


# treeCSV = os.path.join(rootDir,"Scrapes","eBay","eBayCategoryTree.csv")
# with open(treeCSV, 'r') as csv_file:
#     reader = csv.reader(csv_file)

#     for row in reader: 
#         ProcessTreeRow(row)
        

import os
path = "standard"
for root, d_names, f_names in os.walk(path):
    # print(root, d_names, f_names)
    checklist_txt_path = os.path.join(root,"topps_checklist.txt")
    if len(d_names) == 0:
        if os.path.exists(checklist_txt_path):
            with open(checklist_txt_path, 'r', encoding='utf-8') as csv_file:
                reader = csv.reader(csv_file)
                checklist_string = ""
                sub_path = []
                for row in reader: 
                    firstWord = row[0].split(' ')[0]
                    if firstWord.find('-') == -1 and (firstWord.isnumeric() == False or int(firstWord) > 1800):
                        # new category
                        if checklist_string == "":
                            # print(*sub_path)
                            sub_path.append(row[0].replace('/',' '))
                        else:
                            #   save checklist string as csv to current folder + current sub-folder
                            print(sub_path)
                            checklist_dir = os.path.join(root,*sub_path)
                            os.makedirs(checklist_dir, exist_ok=True)
                            checklist_path = os.path.join(checklist_dir,"checklist.csv")
                            with open(checklist_path, 'w') as checklist_file:
                                checklist_file.write(checklist_string)
                                checklist_file.close()
                            sub_path_str1 = abspath(os.path.join("",*sub_path))
                            sub_path_str = sub_path_str1[47:]
                            print(sub_path_str)
                            description_path = os.path.join(checklist_dir,"description.md")
                            with open(description_path, 'w') as description_file:
                                description_file.write(sub_path_str)
                                description_file.close()
                            #   clear sub-folder string
                            sub_path = []
                            sub_path.append(row[0].replace('/',' '))
                            checklist_string = ""
                    else:

                        # card numbers either have a - in them or are a number
                        # add to checklist string
                        checklist_string = checklist_string + firstWord + "," + row[0][(len(firstWord) + 1):] + "\n"
                        # else
                        #   append to current sub-folder path 
                checklist_dir = os.path.join(root,*sub_path)
                os.makedirs(checklist_dir, exist_ok=True)
                checklist_path = os.path.join(checklist_dir,"checklist.csv")
                print(checklist_path)
                with open(checklist_path, 'w') as checklist_file:
                    checklist_file.write(checklist_string[47:])
                    checklist_file.close()

                description_path = os.path.join(checklist_dir,"description.md")
                print(description_path)
                
                sub_path_str = abspath(os.path.join("",*sub_path))
                print(sub_path_str)
                with open(description_path, 'w') as description_file:
                    description_file.write(sub_path_str)
                    description_file.close()