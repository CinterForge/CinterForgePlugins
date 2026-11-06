import urllib.request 
import time

startSet = 0
endSet = 391200
for i in range(startSet,endSet+1, 200):
    url = "https://www.beckett.com/sets/All/" + str(i)
    file = "Becketts/" + str(i) + ".html"
    print(file + "," + url)
    urllib.request.urlretrieve(url, file)
    time.sleep(0.5)
