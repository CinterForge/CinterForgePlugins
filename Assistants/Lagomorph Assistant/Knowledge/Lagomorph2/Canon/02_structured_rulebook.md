
# Lagomorph Structured Rulebook

## Game Overview
Lagomorph is a strategy game combining economic management and tactical warfare.
The player commands a colony attempting to defeat a rival colony by building an
economy, expanding territory, and deploying military forces.

Victory requires balancing:

- Population growth
- Food production
- Industrial infrastructure
- Territorial control
- Land, sea, and air military units

## Starting the Game

The manual describes the original process:

1. Launch the game.
2. Enter the manual verification code.
3. Choose the number of players.
4. Start a new game or restore a saved game.
5. Select the planet where the conflict occurs.

The game was designed for a 16‑color display.

## The Interface

The main interface contains:

- Game board
- Z.I.P. window
- Menus
- Command controls

### Z.I.P. Window Modes

Purchase – buy new pieces  
Information – review economic stats  
Zoom – magnify a board region  

## Economy Model

Resources tracked:

Money – current funds  
Population – total rabbits in colony  
Workers – population available for maintenance  
Income – cash earned daily  
Food – determines population growth  

### Food and Population

If food supply exceeds population needs, population grows.
If food is insufficient, population declines.

Population growth is approximately proportional to excess food.

## Production Chain

Infrastructure dependencies:

Food → Population → Workers  
Oil Refinery → Industrial production  
Factory → Land units  
Seaport → Naval units  
Airport → Air units

## Territory Rules

Pieces must be placed in controlled territory.

Large pieces occupying multiple squares require control of
all squares covered.

Sea squares cannot be claimed like land squares.

## Movement

Units move according to movement statistics and terrain rules.

### Transport Units

Transport ships can carry land units.

Capacity:
- 4 pieces maximum
- Total weight ≤ 6

## Combat

Combat is probabilistic.

Damage depends on:

- Attack strength
- Defense strength
- Distance
- Range divisor

Return fire may occur.

### Aircraft

Planes must:

- Take off before movement or combat
- Land before fuel runs out

Otherwise they crash.

### Bombing

Bombers affect a 2×2 area beneath them.

Both units and structures may be damaged.

### Repair

Repair units can restore damaged infrastructure
such as factories or seaports.

## Viewing Levels

Different layers of the battlefield:

Subsurface – submarines  
Sea level – ships and many structures  
Higher levels – aircraft and elevated units

## Units

### Land Units

Infantry – defensive unit  
Artillery – long range firepower  
Jeep – fast scout unit  
Tank – heavy assault unit  
Repair Unit – restores damaged structures

### Sea Units

Fishing Boat – economic support  
Transport – carries land units  
Submarine – stealth naval unit  
Battleship – heavy naval combat unit  
Aircraft Carrier – mobile airbase

### Air Units

Fighter – air superiority  
Bomber – heavy strike unit

## Commands

Menus include:

File  
View  
Information  
Actions  

Actions allow purchasing, moving, attacking, grouping,
bombing, landing, takeoff, and repair.
