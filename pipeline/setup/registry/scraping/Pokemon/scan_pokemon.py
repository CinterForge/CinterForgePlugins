import pypokedex, json

# pokemon = pypokedex.get(dex=1025)  # DEX must be a valid _national_ pokedex
# print((pokemon.__dict__))                           # number
pokemon2 = pypokedex.get(name="Miraidon")  # NAME must be a valid name of a pokemon
print((pokemon2.__dict__))

# Get instance attributes as a dictionary
attributes_dict = vars(pokemon2) 

# Serialize to JSON string
json_output = json.dumps(attributes_dict, indent=4) 

print(json_output)



