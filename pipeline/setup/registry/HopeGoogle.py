#!/usr/bin/python3

import os
import os.path
from os.path import dirname, abspath
import time
import argparse

# URLs and paths     
# pip install requests-file
import requests
import urllib.request
import pathlib
import shutil
import json

#Google
#pip install google-api-python-client
#pip install google-auth-oauthlib
# from google.auth.transport.requests import Request
# from google.oauth2.credentials import Credentials
# from google_auth_oauthlib.flow import InstalledAppFlow
# from googleapiclient.discovery import build
# from googleapiclient.errors import HttpError

#Excel
#pip install openpyxl 
from openpyxl import load_workbook
from openpyxl import Workbook
import csv

# url = "https://docs.google.com/spreadsheets/export?exportFormat=xlsx&id=" + my_sheet_id
# If modifying these scopes, delete the file token.json.
# SCOPES = ["https://www.googleapis.com/auth/spreadsheets.readonly"]
# my_email = "pete@collectibleintelligence.com"
# client_id = "144515149184-fua5ecl38hriq5u5lhfuqnfn0if7tgvs.apps.googleusercontent.com"
# my_sheet_id = "1XLfIYumGSFm-SJrb6vbD8aT_mukI4guSIO2AVUsGT2c"
# my_credentials_path  = os.path.join(os.path.dirname(os.path.realpath(__file__)),"credentials.json")

#Default data location - external hard drive
from cf.build_cinterforge.registry.paths import get_paths
_registry_paths = get_paths()
my_data_folder = str(_registry_paths.source_root) + os.sep

# External Drive
my_registry_folder = str(_registry_paths.stage_root)
my_prep_folder = str(_registry_paths.stage_root / "RegistryImages")
my_sheets_output_folder = str(_registry_paths.source_root / "RegistryXLSX")
my_raw_images_folder = str(_registry_paths.raw_images_root)
my_raw_data_folder = str(_registry_paths.raw_data_root)
my_database_folder = str(_registry_paths.database_root)


def login_to_google():
  """Shows basic usage of the Sheets API.
  Prints values from a sample spreadsheet.
  """
  creds = None
  # The file token.json stores the user's access and refresh tokens, and is
  # created automatically when the authorization flow completes for the first
  # time.
  if os.path.exists("token.json"):
    creds = Credentials.from_authorized_user_file("token.json", SCOPES)
  # If there are no (valid) credentials available, let the user log in.
  if not creds or not creds.valid:
    if creds and creds.expired and creds.refresh_token:
      creds.refresh(Request())
    else:
      flow = InstalledAppFlow.from_client_secrets_file(
          my_credentials_path, SCOPES
      )
      creds = flow.run_local_server(port=0)
    # Save the credentials for the next run
    with open("token.json", "w") as token:
      token.write(creds.to_json())

  try:
    service = build("sheets", "v4", credentials=creds)
    # Call the Sheets API
    sheet = service.spreadsheets()
    return sheet
    
  except HttpError as err:
    print(err)
  return 0

import json


