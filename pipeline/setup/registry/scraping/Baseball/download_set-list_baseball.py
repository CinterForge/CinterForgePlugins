import urllib.request 
import time

startSet = 1866
endSet = 2024
for i in range(startSet,endSet+1):
    url = "https://www.tcdb.com/ViewAll.cfm/sp/Baseball/year/" + str(i)
    file = "Sets/" + str(i) + ".html"
    urllib.request.urlretrieve(url, file)
    print(file + "," + url)
    time.sleep(0.5)
