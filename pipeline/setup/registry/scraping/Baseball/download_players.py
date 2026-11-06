import urllib.request 
import time

from string import ascii_uppercase as alc
for i in alc:
    url = "https://www.tcdb.com/Names.cfm/sp/Baseball/let/" + i + "?MODE=GET"
    file = "Baseball/" + i + ".html"
    urllib.request.urlretrieve(url, file)
    print(file + "," + url)
    time.sleep(1)