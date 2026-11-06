#
# CinterRegistry.py
# Copyright 2025 CinterForge, Inc.
#


import os   
import threading , asyncio, subprocess
from cf.build_cinterforge.registry.pokemon import Pokemon
from cf.build_cinterforge.registry.magic import Magic
from cf.build_cinterforge.registry.yugioh import YuGiOh
from cf.io.CinterUCI import generate_mosaic
from cf.io.CinterUCI import generate_mosaic_pff
from cf.io.CinterUCI import generate_uci_files
from cf.io.CinterUCI import generate_card_pffs
from cf.io.CinterUCI import update_downloaded_images
from cf.io.CinterUCI import registry_templates
from cf.io.CinterUCI import recognize_registry
from cf.io.CinterUCI import ocr_registry
from cf.io.CinterUCI import generate_registry_colors
from cf.io.CinterUCI import generate_registry_coords
from cf.io.CinterUCI import generate_data_csv
from cf.io.CinterUCI import create_ocr_database

# Main dispatching routine for registry commands
# Cinter session is passed in
my_registry_py_path  = os.path.join(os.path.dirname(os.path.realpath(__file__)),"create_registry.py")
my_registry_command = "python3 " + my_registry_py_path

def getPlugin(params):
   print("Plugin called: " + params)
   if("POKEMN" in params):
      return Pokemon(params)
   if("WIZCST" in params):
      return Magic(params)
   if("KONAMI" in params):
      return YuGiOh(params)
   return None

def isCorrectMachine(cinter, params):
   print("isCorrectMachine called: " + params)
   if(cinter.machineName in params):
      return True
   return False
   
async def handleRegistryCommand(cinter):
  try:
    # print("Processing prompt " + cinter.commandString)
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    cinter.params = cinter.commandString[(questionIndex+1):]
    regParamStart = len(command) + 2
    regParamString = cinter.params[regParamStart:]

    #registry commands must specify a machine
    if isCorrectMachine(cinter, regParamString) == False:
      return
    
    cinter.plugin = getPlugin(regParamString)
    if cinter.plugin == None:
      if hasattr(cinter,"discord_context"):
        await cinter.discord_context.send(f"{cinter.machineName}: Must specify a card type (WIZCST, KONAMI, POKEMN) with " + command)
      return
    

    # print(command)

    # CinterRegistry
    if command == "reg_source":
      await update_registry_source_data(cinter)
    elif command == "reg_data":
      await generate_data(cinter)
    elif command == "reg_image":
      await download_source_images(cinter)
    elif command == "reg_uci":
      await generate_ucis(cinter)
    elif command == "reg_csv":
      await csv_registry(cinter)
    elif command == "reg_colors":
      await registry_colors(cinter)
    elif command == "reg_coords":
      await registry_coords(cinter)
    elif command == "reg_ocr":
      await registry_ocr(cinter) 
    elif command == "reg_ocr":
      await registry_ocr_database(cinter)
    elif command == "reg_recognize":
      await registry_recognize(cinter)
    elif command == "reg_templates":
      await registry_template_gen(cinter)

    elif command == "reg_pffs":
      await generate_pffs(cinter)
    elif command == "reg_mosaic":
      await mosaic_registry(cinter)
    # elif command == "reg_gltf":
    #   await generate_gltf(cinter)
    elif command == "reg_publish":
      await publish_registry(cinter)
  except Exception as e:
    pass
    print(str(e))

#Registry command entry points
global gCinter
   
async def fix_registry(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Updating Registry source data Registry using " + regParamString)
      await cinter.plugin.fix_registry(cinter)

async def update_registry_source_data(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Updating Registry source data Registry using " + regParamString)
      await cinter.plugin.download_data(cinter)
  
 #Should only be needed when debugging it - otherwise, should be done when source data is generated/updated
async def generate_data(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Generating Registry Data using " + regParamString)
      await cinter.plugin.generate_excel(cinter)
      await cinter.discord_context.send(f"{cinter.machineName}: Data Generated!")

async def download_source_images(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 2
    regParamString = params[regParamStart:]
    print(regParamString)
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Updating Registry source images using " + regParamString)
      await update_downloaded_images(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Images Updated!")
    
async def mosaic_registry(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    await cinter.discord_context.send(f"{cinter.machineName}: Generating Mosaic of Registry Cards using " + regParamString)
    await generate_mosaic_pff(cinter,  paramArray[0].strip(), paramArray[1].strip())
    await cinter.discord_context.send(f"{cinter.machineName}: Mosaic Generated!")

async def generate_ucis(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    print(regParamString)
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Generating Registry GLTF using " + regParamString)
      await generate_uci_files(cinter, paramArray[0].strip())
      try:
        await cinter.discord_context.send(f"{cinter.machineName}: GLTF Generated!")
      except:
        print("Discord error")

async def generate_pffs(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Generating Registry PFFs using " + regParamString)
      await generate_card_pffs(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: PFFs Generated!")
                    
async def publish_registry(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Publishing Registry Data using " + regParamString)

async def registry_colors(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Scanning Registry Cards using " + regParamString)
      await generate_registry_colors(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Scanning Registry Cards using " + regParamString)


async def registry_cooords(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Scanning Registry Cards using " + regParamString)
      await generate_registry_coords(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Scanning Registry Cards using " + regParamString)

async def registry_template_gen(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Scanning Registry Cards using " + regParamString)
      await registry_templates(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Scanning Registry Cards using " + regParamString)

async def registry_recognize(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Scanning Registry Cards using " + regParamString)
      await recognize_registry(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Scanning Registry Cards using " + regParamString)
 
async def registry_ocr_database(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Merging OCR Data " + regParamString)
      await create_ocr_database(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Merging OCR using " + regParamString)
           
async def registry_ocr(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    # print(command + ": " + params)
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Scanning Registry Cards using " + regParamString)
      await ocr_registry(cinter, paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: Done Scanning Registry Cards using " + regParamString)
  

async def csv_registry(cinter):
    questionIndex = cinter.commandString.index("?")
    command = cinter.commandString[0:questionIndex]
    params = cinter.params
    regParamStart = len(command) + 1
    regParamString = params[regParamStart:]
    paramArray = regParamString.split(', ')
    if hasattr(cinter,"discord_context"):
      await cinter.discord_context.send(f"{cinter.machineName}: Generating CSV of Registry Cards using " + regParamString)
      await generate_data_csv(cinter,  paramArray[0].strip())
      await cinter.discord_context.send(f"{cinter.machineName}: CSV Generated!")