import urllib.request 
import time
import os
import requests
import csv
from bs4 import BeautifulSoup

URL = "https://nslists.com/jaall.htm"
page = requests.get(URL, headers={'User-Agent': ''})

soup = BeautifulSoup(page.content, "lxml")
job_elements = soup.find_all("li")

for job_element in job_elements:
    a_element = job_element.find("a")
    if a_element:
        print(a_element.text.strip())
    else:
        continue
    link_url = a_element["href"]
    print(f"checklist site: {link_url}\n")
    print()
    filename = os.path.splitext(os.path.basename(link_url))[0] + ".csv"
    if not os.path.exists(os.path.join(os.getcwd(), 'NonSports')):
        os.mkdir("NonSports")
    file = open("NonSports/" + filename, "w")
    suburl = "https://nslists.com/" + link_url
    subpage = requests.get(suburl, headers={'User-Agent': ''})
    subsoup = BeautifulSoup(subpage.content, "lxml")
    prelist = subsoup.find_all('pre')
    info = []
    for pre in prelist:
        info.append(pre.text)
    with open ('holder.txt', 'w') as holderfile:
        for i in info:
            try:
                holderfile.write('\n'+ i)
            except:
                holderfile.write('Error parsing')
    with open ('holder.txt') as holderfile:
        o=csv.writer(file)
        for line in holderfile:
            o.writerow(line.split())
    file.close()
    os.remove('holder.txt')

#use selenium
#from selenium import webdriver
#driver = webdriver.Chrome()
#driver.get("https://nslists.com/jaall.htm")
#driver.quit()
