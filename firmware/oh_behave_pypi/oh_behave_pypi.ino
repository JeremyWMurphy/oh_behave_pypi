#include "waveTable.h"
#include <CircularBuffer.hpp> // Ensure you have this library installed
#include <SPI.h>
#include <Entropy.h>

/*
Serial interaction
<W,0,0,0,0,0,0,0> : set wave parameters, <W,(1)channel,(2)wave type,(3)wave length,(4)wave amp,(5)wave inter-pulse length, (6) wave reps, (7) wave baseline>
<S,0> : set state
*/

const uint Fs = 10000;  // Teensy sampling rate

volatile bool enforceEarlyLick = false;  // error out if the mouse licks pre-stim
volatile uint lickMax = 20;              // how many licks are too many licks
const uint lickDebounce = 0.05 * Fs;     // so as not to over-count licks, mouse would have to lick >= 20 Hz for this to under-count

volatile bool waitForNextFrame = false;  // if frame counting wait for a new frame to start to present a stimulus
volatile bool vacReward = true;          // whether to suck off reward using solenoid 2

volatile bool rewardAll = false; // for pairing/shaping

volatile uint contingentStim = 0;  // index of the analog channel that the animal is responding to / detecting

// time lengths
volatile uint trigLen = Fs * 0.2;   // trigger length in samples
volatile uint respLen = Fs * 2;     // how long from stim start is a response considered valid
volatile uint valveLen = Fs * 1;    // how long to open reward valve in samples
volatile uint consumeLen = Fs * 3;  // how long from reward administration does the animal have to consume the reward
volatile uint vacLen = Fs * 1;      // how long to open vac valve in samples
volatile uint removeLen = Fs * 1;
volatile uint transmitLen = Fs * 1;

bool reportData = true;

// channels
// ins
const uint wheelChan = 14;  // analog in
const uint frameChan = 23;  // frame counter channel, interrupt
const uint lickChan = 22;   //lick channel
volatile uint16_t wheelVal = 0;
volatile int lickVal = 0;
// outs
const uint trigChan1 = 0;               // trigger channel;
const uint trigChan2 = 1;               // trigger channel;
const uint trigChan3 = 2;               // trigger channel;
const uint trigChan4 = 3;               // trigger channel;

const uint valveChan1 = 4;              // reward valve
const uint valveChan2 = 6;              // vac line valve for reward removal
volatile bool valveChan1State = false;  // reward valve
volatile bool valveChan2State = false;  // vac line valve for reward removal
const uint barcodePin = 7;

// DACS
const int DAC1_CS = 10; // Controls Analog Out 1 & 2
const int DAC2_CS = 8;  // Controls Analog Out 3 & 4
const int LDAC_PIN = 9; // Common latch pin for both chips

// state definitions
const uint IDLE = 0;
const uint RESET = 1;
const uint GO = 2;
const uint NOGO = 3;
const uint VALVEO = 5;
const uint VALVEC = 6;
const uint TRIGGER = 7;
const uint REWARD = 8;
const uint STIMULUS = 9;
const uint REMOVEREWARD = 11;
const uint TRIALEND = 12;
const uint VALVE2O = 13;
const uint VALVE2C = 14;
volatile uint State = IDLE;

// Behavior tracking
const uint HIT = 1;
const uint MISS = 2;
const uint CW = 3;
const uint FA = 4;
const uint LICK = 5;
volatile uint trialOutcome = 0;
volatile uint latestOutcome = 0;

// general timers/trackers
volatile bool stimEnd = false;

volatile bool respStart = true;
volatile bool respEnd = false;
volatile bool hasResponded = false;
volatile uint32_t respT = 0;

volatile uint lickCount = 0;
volatile uint lickLow = 0;
volatile bool firstLick = true;
volatile bool earlyStart = false;
volatile uint32_t earlyT = 0;

volatile bool dispStart = true;
volatile uint32_t dispT = 0;

volatile bool consumeStart = true;
volatile uint32_t consumeT = 0;

volatile bool removeStart = true;
volatile uint32_t removeT = 0;

volatile bool trialEndStart = true;
volatile uint32_t transmitT = 0;

volatile bool trigStart = true;
volatile bool trigEnd = false;
volatile uint32_t trigT = 0;

// waveform parameters to be set over serial for each of the 4 DAC channels
volatile uint waveType[4] = { 1, 1, 1, 1 };   // wave types: 0=whale, 1=square, 2=rampup, 3=rampdown, 4=pyramid, 5=gauss
volatile uint waveDur[4] = { 20, 0, 0, 0 };   // duration of pulse, set via serial in ms, converted to sample points
volatile uint waveAmp[4] = { 0, 0, 0, 0 };    // max voltage amplitude, in 12bit (0-4095)
volatile uint waveIPI[4] = { 20, 0, 0, 0 };   // duration between pulses, set via serial in ms, converted to sample points
volatile uint waveReps[4] = { 5, 0, 0, 0 };   // number of times to repeat wave pulse and interpulse interval
volatile float whaleStep[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  // specific to asymCos variables
volatile float whalePhase[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // specific to asymCos variables
volatile float gaussStep[4] = { 0.0f, 0.0f, 0.0f, 0.0f };  // specific to gauss variables
volatile float gaussPhase[4] = { 0.0f, 0.0f, 0.0f, 0.0f }; // specific to gauss variables
volatile uint waveBase[4] = { 0, 0, 0, 0 };   // baseline prior to stimulus onset, in ms, converted to sample points
// waveform tracking
volatile uint wavIncrmntr[4] = { 0, 0, 0, 0 };  // for keeping track of where we are in a given stimulus presentation
volatile uint repCntr[4] = { 0, 0, 0, 0 };      // for keeping track of pulse repetitions
volatile uint ipiCntr[4] = { 0, 0, 0, 0 };      // for keeping track of where we are in an interpulse interval
volatile uint BaseCntr[4] = { 0, 0, 0, 0 };     // for keeping track of where we are in a baseline period
volatile uint waveParams[7] = { 0, 0, 0, 0, 0, 0, 0 };
volatile bool inIpi[4] = { false, false, false, false };
volatile bool inBase[4] = { true, true, true, true };
volatile bool stimOn[4] = { true, true, true, true };
volatile bool stimBegin[4] = { false, false, false, false };
volatile uint16_t  curVal[4] = { 0, 0, 0, 0 };
volatile uint chanSelect = 0;  //
const uint waveMax = 4095;     // it's a 12bit dac, so this will always be the max voltage out

// Binary telemetry packet & queue (26 bytes per frame)
const uint8_t TELEMETRY_SYNC_0 = 0xAA;
const uint8_t TELEMETRY_SYNC_1 = 0x55;

struct __attribute__((packed)) BinaryTelemetryFrame {
  uint8_t  sync0;
  uint8_t  sync1;
  uint32_t loopNum;
  uint32_t frameNum;
  uint16_t stateNum;
  uint16_t outcomeNum;
  uint16_t val0;
  uint16_t val1;
  int16_t  lick;
  uint16_t wheel;
  uint8_t  v1State;
  uint8_t  v2State;
  uint8_t  barcode;
  uint8_t  checksum;
};

static_assert(sizeof(BinaryTelemetryFrame) == 26, "Unexpected binary frame size");

// 512 frames @ 10 kHz ≈ 51 ms buffer cushion
CircularBuffer<BinaryTelemetryFrame, 512> telemetryQueue;

uint8_t computeTelemetryChecksum(const BinaryTelemetryFrame &pkt) {
  const uint8_t *raw = reinterpret_cast<const uint8_t *>(&pkt);
  uint8_t xor_val = 0;
  for (size_t i = 2; i < sizeof(BinaryTelemetryFrame) - 1; i++) {
    xor_val ^= raw[i];
  }
  return xor_val;
}

// Serial inbound command buffer
const byte numChars = 255;
char receivedChars[numChars];
volatile bool newData = false;
volatile char msgCode;
uint param_id;
uint param_val;

// Counters
volatile uint32_t loopCount = 0;
volatile uint32_t frameCount = 0;
volatile uint32_t curFrame = 0;       // for waiting for next frame to begin trial
volatile uint32_t lastFrame = 0;      // for triggering frames of a camera
volatile bool frameWaitStart = true;  // for waiting for next frame to begin trial

// barcode
volatile uint32_t barcode;

const uint barcodeInterval = Fs * 5;     // send a barcode every n secs
const uint barcodeTime = Fs * 0.03;      // time of each ttl bit
const uint barcodeInitTime = Fs * 0.01;  // sending hi/lo to mark begin and end of barcode
const uint barcodecloseTime = Fs * 0.01;    // sending hi/lo to mark begin and end of barcode

const uint32_t barcodeMax = 4294967295;
const uint32_t barcodeBits = 32;
volatile uint32_t barcodeDigit;
volatile uint32_t bitIdx = 0;

volatile bool initcodeStart = true;
volatile bool barcodeStart = false;
volatile bool closecodeStart = false;

volatile bool barcodeOn = false;
volatile bool initcodeOn = false;
volatile bool initState = false;
volatile bool closeState = false;
volatile bool closecodeOn = false;

volatile uint32_t barcodeT = 0;
volatile uint32_t barcodeEndT = 0;
volatile uint32_t initT = 0;
volatile uint32_t closeT = 0;
volatile uint32_t initCount = 0;
volatile uint32_t closeCount = 0;
volatile uint32_t closecodeT = 0;

volatile bool requestDacZero = false;

IntervalTimer t1;

// ====================================================================
// FORWARD DECLARATIONS (FUNCTION PROTOTYPES)
// ====================================================================
void ohBehave();
void pollData();
void dataReport();
void recvSerial();
void parseData();
void genBarcode();
void waveWrite();
void goNoGo();
void justStim();
void justReward();
void removeReward();
void endOfTrialCleanUp();
void frameCounter();
void open_valve1();
void open_valve2();
void close_valve1();
void close_valve2();
void fireTrig();
void queueTelemetry();
uint8_t computeTelemetryChecksum(const BinaryTelemetryFrame &pkt);
uint16_t linspace(float const n, float const d1, float const d2, uint const i);
void write_4channel_sync(uint16_t ch1, uint16_t ch2, uint16_t ch3, uint16_t ch4);

void setup() {

  analogReadResolution(12);
  Serial.begin(115200);

  //setup dacs
  pinMode(DAC1_CS, OUTPUT);
  pinMode(DAC2_CS, OUTPUT);
  pinMode(LDAC_PIN, OUTPUT);    
  // Set default inactive high states
  digitalWriteFast(DAC1_CS, HIGH);
  digitalWriteFast(DAC2_CS, HIGH);
  digitalWriteFast(LDAC_PIN, HIGH); // Lock internal DAC registers    
  SPI.begin();

  pinMode(valveChan1, OUTPUT);
  digitalWrite(valveChan1, LOW);

  pinMode(valveChan2, OUTPUT);
  digitalWrite(valveChan2, LOW);

  pinMode(trigChan1, OUTPUT);
  digitalWrite(trigChan1, LOW);

  pinMode(trigChan2, OUTPUT);
  digitalWrite(trigChan2, LOW);

  pinMode(trigChan3, OUTPUT);
  digitalWrite(trigChan3, LOW);

  pinMode(trigChan4, OUTPUT);
  digitalWrite(trigChan4, LOW);

  pinMode(lickChan, INPUT_PULLDOWN);

  pinMode(barcodePin, OUTPUT);  // initialize digital pin
  digitalWrite(barcodePin, LOW);

  // Initialize the hardware entropy engine
  Entropy.Initialize(); 
  barcode = Entropy.random();

  // start main interrupt timer program at specified sample rate
  t1.begin(ohBehave, 1E6 / Fs);
}

// functions called by timer should be short, run as quickly as
// possible, and should avoid calling other functions if possible.

void ohBehave() {
  // 1. TIMING CRITICAL: Read physical sensors and advance tracking ticks
  pollData();    
  genBarcode(); 
  loopCount++;

  // STATE MACHINE 
  switch (State) {
    case IDLE:
      break;

    case RESET:
      loopCount = 0;
      frameCount = 0;
      barcode = Entropy.random();
      State = IDLE;
      break;

    case GO:
    case NOGO:
      goNoGo(); // Execute stimulus monitoring and response checks
      break;

    case TRIGGER:
      fireTrig();
      break;

    case VALVEO:
      open_valve1();
      break;

    case VALVEC:
      close_valve1();
      break;

    case REWARD:
      justReward();
      break;

    case STIMULUS:
      justStim();
      break;

    case REMOVEREWARD:
      removeReward();
      break;

    case TRIALEND:
      endOfTrialCleanUp();
      break;

    case VALVE2O:
      open_valve2();
      break;

    case VALVE2C:
      close_valve2();
      break;

    default:
      State = IDLE;
      break;
  }

  queueTelemetry();

}

// State functions
void goNoGo() {
  
  if (waitForNextFrame && frameWaitStart) {  
    curFrame = frameCount;
    frameWaitStart = false;
  } else if (!waitForNextFrame || frameCount > curFrame) {  
    
    // 1. RUN WAVEFORM UPDATE
    waveWrite();                                            

    // CASE A: Stimulus has not physically started playing yet (Baseline / Pre-stim window)
    if (!stimBegin[contingentStim]) {
      if (enforceEarlyLick) {
        if (lickVal == HIGH && firstLick) {
          lickCount = 1;
          firstLick = false;
        } else if (lickLow < lickDebounce) {
          if (lickVal == LOW) {
            lickLow++;
          } else {
            lickLow = 0;
          }
        } else if (lickLow >= lickDebounce && lickVal == HIGH) {
          lickCount++;
          lickLow = 0;
        }
        
        // If mouse licks too much pre-stim, abort trial instantly
        if (lickCount > lickMax) {
          latestOutcome = LICK;
          lickCount = 0;
          lickLow = 0;
          firstLick = true;
          State = TRIALEND;
        }
      }
    } 
    
    // CASE B: Stimulus is active and the animal is inside the valid response window
    else if (stimBegin[contingentStim] && !respEnd) {
      if (respStart) {  
        respT = loopCount; // Lock precise frame-start timestamp
        respStart = false;
      }
      
      if (!hasResponded && lickVal == HIGH) {  
        hasResponded = true; // Lick captured!
      }

      // Check if response time window has run out
      if (loopCount - respT > respLen) {
        respEnd = true;
      }
    } 
    
    // CASE C: Response window closed. Evaluate behavioral outcome metrics.
    else if (respEnd) {  
      if (hasResponded) {  
        latestOutcome = (State == GO) ? HIT : FA;
      } else {  
        latestOutcome = (State == GO) ? MISS : CW;
      }

      // Route the trial state to reward delivery or jump to cleanup
      if (latestOutcome == HIT || (rewardAll && State == GO)) {
        State = REWARD;
      } else {
        State = TRIALEND;
      }
    }
  }
}

void justStim() {
  if (waitForNextFrame && frameWaitStart) {  
    curFrame = frameCount;
    frameWaitStart = false;
  } else if (!waitForNextFrame || frameCount > curFrame) {
    waveWrite();    
    if (stimEnd) {  
      State = TRIALEND;
    }
  }
}

void justReward() {
  if (dispStart) {
    dispT = loopCount;
    dispStart = false;
  }
  if (loopCount - dispT < valveLen) {
    open_valve1();
  } else {
    close_valve1();
    if (consumeStart) {
      consumeT = loopCount;
      consumeStart = false;
    }
    if (loopCount - consumeT > consumeLen) {
      State = vacReward ? REMOVEREWARD : TRIALEND;
    }
  }
}

void removeReward() {
  if (removeStart) {
    removeT = loopCount;
    removeStart = false;
    open_valve2();
  } else if (loopCount - removeT > removeLen) {
    State = TRIALEND;
    close_valve2();
  }
}

void endOfTrialCleanUp() {
  
  if (trialEndStart) {
  
    trialOutcome = latestOutcome; 
    trialEndStart = false;
    transmitT = loopCount;

    // general end of trial/state reset
    for (int i = 0; i < 4; i++) {
      stimOn[i] = true;
      stimBegin[i] = false;
      inBase[i] = true;
      BaseCntr[i] = 0;
      repCntr[i] = 0;
      whalePhase[i] = 0.0f;
      gaussPhase[i] = 0.0f;
      wavIncrmntr[i] = 0;
      inIpi[i] = false;
      ipiCntr[i] = 0;
      curVal[i] = 0;
    }
    
    close_valve1();
    close_valve2();
    digitalWrite(trigChan1, LOW);
    digitalWrite(trigChan2, LOW);
    digitalWrite(trigChan3, LOW);
    digitalWrite(trigChan4, LOW);

    requestDacZero = true; 
    
    stimEnd = false;
    respEnd = false;
    hasResponded = false;
    respStart = true;
    dispStart = true;
    consumeStart = true;
    removeStart = true;
    frameWaitStart = true;
    lickCount = 0;
    lickLow = 0;
    firstLick = true;

  } 
  else if (loopCount - transmitT > transmitLen) {
    trialEndStart = true;
    trialOutcome = 0;
    latestOutcome = 0;
    State = IDLE;
  }
}

void fireTrig() {
  // fire a digital pulse on all trigger channels
  if (trigStart) {
    trigT = loopCount;
    trigStart = false;
  }
  if (loopCount - trigT > trigLen) {
    State = IDLE;
    trigStart = true;
    digitalWrite(trigChan1, LOW);
    digitalWrite(trigChan2, LOW);
    digitalWrite(trigChan3, LOW);
    digitalWrite(trigChan4, LOW);
  } else {
    digitalWrite(trigChan1, HIGH);
    digitalWrite(trigChan2, HIGH);
    digitalWrite(trigChan3, HIGH);
    digitalWrite(trigChan4, HIGH);
  }
}

void waveWrite() {
  if (!stimEnd) {
    // Waveform generator loop
    for (int i = 0; i < 4; i++) {  
      if (waveDur[i] == 0 || waveReps[i] == 0) {       
        stimOn[i] = false;
      }
      if (stimOn[i]) {                       
        if (inBase[i] && waveBase[i] > 0) {  
          curVal[i] = 0;                     
          BaseCntr[i]++;                     
          if (BaseCntr[i] >= waveBase[i]) {
            inBase[i] = false;  
            BaseCntr[i] = 0;    
          }
        } else if (inIpi[i]) {             
          curVal[i] = 0;                   
          ipiCntr[i]++;                    
          if (ipiCntr[i] >= waveIPI[i]) {  
            inIpi[i] = false;              
            ipiCntr[i] = 0;                
          }
        } else {  
          stimBegin[i] = true;     
          if (waveType[i] == 0) {  // Whale stim
            int indexA = (int)whalePhase[i];
            if (indexA < 0) indexA = 0;
            if (indexA >= SamplesNum) indexA = SamplesNum - 1;
            int indexB = indexA + 1;
            if (indexB >= SamplesNum) {
              indexB = 0; 
            }

            float fraction = whalePhase[i] - (float)indexA;
            float fineInterp = (float)asymCos[indexA] + fraction * ((float)asymCos[indexB] - (float)asymCos[indexA]);
            float scaled = roundf((fineInterp / 4095.0f) * (float)waveAmp[i]);
            if (scaled < 0.0f) scaled = 0.0f;
            if (scaled > 4095.0f) scaled = 4095.0f;
            curVal[i] = (uint16_t)scaled;

            whalePhase[i] += whaleStep[i];
            if (whalePhase[i] >= (float)SamplesNum) {
              whalePhase[i] -= (float)SamplesNum; 
            }

          } else if (waveType[i] == 1) {  // Square wave
            curVal[i] = (uint16_t)(waveAmp[i] > waveMax ? waveMax : waveAmp[i]);
          } else if (waveType[i] == 2) {  // Ramp up
            curVal[i] = linspace((float)waveDur[i], 0.0f, (float)waveAmp[i], wavIncrmntr[i]);
          } else if (waveType[i] == 3) {  // Ramp down
            curVal[i] = linspace((float)waveDur[i], (float)waveAmp[i], 0.0f, wavIncrmntr[i]);
          } else if (waveType[i] == 4) {  // Pyramid
            uint halfUp = waveDur[i] / 2;
            uint halfDown = waveDur[i] - halfUp;
            if (wavIncrmntr[i] < halfUp) {
              curVal[i] = linspace((float)halfUp, 0.0f, (float)waveAmp[i], wavIncrmntr[i]);
            } else {
              curVal[i] = linspace((float)halfDown, (float)waveAmp[i], 0.0f, wavIncrmntr[i] - halfUp);
            }
          } else if (waveType[i] == 5) {  // Gauss
            int indexA = (int)gaussPhase[i];
            if (indexA < 0) indexA = 0;
            if (indexA >= SamplesNum) indexA = SamplesNum - 1;
            int indexB = indexA + 1;
            if (indexB >= SamplesNum) {
              indexB = 0; 
            }

            float fraction = gaussPhase[i] - (float)indexA;
            float fineInterp = (float)gauss[indexA] + fraction * ((float)gauss[indexB] - (float)gauss[indexA]);
            float scaled = roundf((fineInterp / 4095.0f) * (float)waveAmp[i]);
            if (scaled < 0.0f) scaled = 0.0f;
            if (scaled > 4095.0f) scaled = 4095.0f;
            curVal[i] = (uint16_t)scaled;

            gaussPhase[i] += gaussStep[i];
            if (gaussPhase[i] >= (float)SamplesNum) {
              gaussPhase[i] -= (float)SamplesNum; 
            }
          }
          wavIncrmntr[i] = wavIncrmntr[i] + 1;
        }

        if (wavIncrmntr[i] >= waveDur[i]) {    
          if (waveReps[i] > 0 && repCntr[i] < waveReps[i] - 1) {  
            repCntr[i] = repCntr[i] + 1;       
            whalePhase[i] = 0.0f;
            gaussPhase[i] = 0.0f;
            wavIncrmntr[i] = 0;  
            inIpi[i] = (waveIPI[i] > 0);
            curVal[i] = 0;
          } else {  
            repCntr[i] = 0;
            whalePhase[i] = 0.0f;
            gaussPhase[i] = 0.0f;
            wavIncrmntr[i] = 0;
            inIpi[i] = false;  
            stimOn[i] = false;
            curVal[i] = 0;
          }
        }
      }
    }

    write_4channel_sync(curVal[0],curVal[1],curVal[2],curVal[3]); 

    // Check if all stimuli are done
    if (stimOn[0] || stimOn[1] || stimOn[2] || stimOn[3]) {
      // Still running...
    } else {
      stimEnd = true;
    }
  }
}


void pollData() {
  // get data in values
  wheelVal = analogRead(wheelChan);
  lickVal = digitalRead(lickChan);
}

void queueTelemetry() {
  BinaryTelemetryFrame pkt;
  pkt.sync0      = TELEMETRY_SYNC_0;
  pkt.sync1      = TELEMETRY_SYNC_1;
  pkt.loopNum    = loopCount;
  pkt.frameNum   = frameCount;
  pkt.stateNum   = static_cast<uint16_t>(State);
  pkt.outcomeNum = static_cast<uint16_t>(trialOutcome);
  pkt.val0       = curVal[0];
  pkt.val1       = curVal[1];
  pkt.lick       = static_cast<int16_t>(lickVal);
  pkt.wheel      = wheelVal;
  pkt.v1State    = valveChan1State ? 1 : 0;
  pkt.v2State    = valveChan2State ? 1 : 0;
  pkt.barcode    = static_cast<uint8_t>(barcodeDigit ? 1 : 0);
  pkt.checksum   = 0;
  pkt.checksum   = computeTelemetryChecksum(pkt);

  telemetryQueue.push(pkt);
}

void frameCounter() {
  frameCount++;
}

void recvSerial() {

  static boolean recvInProgress = false;
  static byte ndx = 0;
  const char startMarker = '<';
  const char endMarker = '>';
  char rc; // Removed volatile for clean hardware registry handling

  while (Serial.available() > 0 && newData == false) {
    rc = Serial.read();
    if (recvInProgress == true) {
      if (rc != endMarker) {
        receivedChars[ndx] = rc;
        ndx++;
        if (ndx >= numChars) {
          ndx = numChars - 1;
        }
      } else {
        receivedChars[ndx] = '\0';  
        recvInProgress = false;
        ndx = 0;
        newData = true; 
      }
    } else if (rc == startMarker) {
      recvInProgress = true;
    }
  }
}

void parseData() {  

  int cntr = 0;
  char *ptr;
  
  if (newData == true) {
    char *strtokIndx; 
    strtokIndx = strtok((char *)receivedChars, ",");  
    if (strtokIndx == NULL) {
      newData = false;
      return;
    }
    msgCode = *strtokIndx;
    
    if (msgCode == 'W') {  
      for (int k = 0; k < 7; k++) {
        waveParams[k] = 0;
      }
      ptr = strtok(NULL, ",");
      while ((ptr != NULL) && (cntr < 7)) {
        int rawVal = atoi(ptr);
        waveParams[cntr] = (rawVal < 0) ? 0 : (uint)rawVal;
        cntr++;
        ptr = strtok(NULL, ",");
      }
      
      uint targetChan = waveParams[0];
      if (targetChan > 3) {
        // Bad channel selection, defaulting to channel 0
        targetChan = 0;
      }
      
      uint clampedAmp = (waveParams[3] > waveMax) ? waveMax : waveParams[3];

      // Calculate temporal boundaries locally
      uint calculatedDur = (uint)round((waveParams[2] / 1000.0) * Fs);
      
      // Whale and Gaussian LUT waveforms require a minimum duration when active
      if ((waveParams[1] == 0 || waveParams[1] == 5) && calculatedDur > 0 && calculatedDur <= SamplesNum) {
        calculatedDur = SamplesNum - 1;
      }
      
      uint calculatedIPI  = (uint)round((waveParams[4] / 1000.0) * Fs);
      uint calculatedBase = (uint)round((waveParams[6] / 1000.0) * Fs);
      float calculatedWhale = (calculatedDur > 0) ? ((float)(SamplesNum - 1) / (float)calculatedDur) : 0.0f;
      float calculatedGauss = (calculatedDur > 0) ? ((float)(SamplesNum - 1) / (float)calculatedDur) : 0.0f;

      // ========================================================
      // ATOMIC UPDATE ZONE: Safely push new parameters to arrays
      // ========================================================
      noInterrupts();
      chanSelect = targetChan;
      waveType[chanSelect] = waveParams[1];
      waveDur[chanSelect] = calculatedDur;
      waveAmp[chanSelect] = clampedAmp;
      waveIPI[chanSelect] = calculatedIPI;
      waveReps[chanSelect] = waveParams[5];
      waveBase[chanSelect] = calculatedBase;
      whaleStep[chanSelect] = calculatedWhale;
      gaussStep[chanSelect] = calculatedGauss; 
      interrupts();
      // ========================================================
       
    } else if (msgCode == 'S') {                                                             
      ptr = strtok(NULL, ",");
      if (ptr != NULL) {
        int rawState = atoi(ptr);
        if (rawState >= 0) {
          noInterrupts();
          State = (uint)rawState;
          interrupts();
        }
      }
    } else if (msgCode == 'P') {  
      ptr = strtok(NULL, ",");
      if (ptr != NULL) {
        int rawId = atoi(ptr);
        ptr = strtok(NULL, ",");
        if (ptr != NULL && rawId >= 0) {
          int rawVal = atoi(ptr);
          param_id = (uint)rawId;
          param_val = (rawVal < 0) ? 0 : (uint)rawVal;
          
          noInterrupts(); // Guard configuration updates
          if (param_id == 1) {  
            enforceEarlyLick = (param_val == 1);
          } else if (param_id == 2) {  
            lickMax = param_val;
          } else if (param_id == 3) {  
            waitForNextFrame = (param_val == 1);
          } else if (param_id == 4) {  
            contingentStim = (param_val < 4) ? param_val : 0;
          } else if (param_id == 5) {  
            trigLen = (uint)round((param_val / 1000.0) * Fs);
          } else if (param_id == 6) {  
            respLen = (uint)round((param_val / 1000.0) * Fs);
          } else if (param_id == 7) {  
            valveLen = (uint)round((param_val / 1000.0) * Fs);
          } else if (param_id == 8) {  
            consumeLen = (uint)round((param_val / 1000.0) * Fs);     
          } else if (param_id == 10) {  
            transmitLen = (uint)round((param_val / 1000.0) * Fs);
          } else if (param_id == 11) {  
            removeLen = (uint)round((param_val / 1000.0) * Fs);
          } else if (param_id == 12) {  
            rewardAll = (param_val == 1);
          }
          interrupts();
        }
      }
    }
    newData = false;
  }
}


void genBarcode() {
  if (loopCount - barcodeEndT > barcodeInterval) { // Time to write a barcode
    
    if (initcodeStart){
      initT = loopCount;
      initcodeOn = true;
      initcodeStart = false;
      initCount = 0;
      barcodeDigit = 0;
      digitalWrite(barcodePin, initState);
    } 
    else if (initcodeOn){
      if (loopCount - initT >= barcodeInitTime && initCount < 2){
        barcodeDigit = !barcodeDigit;
        digitalWrite(barcodePin, barcodeDigit);
        initT = loopCount;
        initCount++;
      } 
      else if (loopCount - initT >= barcodeInitTime && initCount >= 2){
        initcodeOn = false;
        bitIdx = 0;
        
        // HARDENED OVERFLOW GUARD: Prevent silent 32-bit tracking overflows
        barcode++; 
        if (barcode >= barcodeMax) {
          barcode = 1; 
        }
        
        barcodeOn = true;
        barcodeT = loopCount;
        barcodeDigit = bitRead(barcode, bitIdx);
        digitalWrite(barcodePin, barcodeDigit);
      }
    } 
    else if (barcodeOn) {
      if (loopCount - barcodeT >= barcodeTime && bitIdx < barcodeBits - 1){
        bitIdx++;
        barcodeDigit = bitRead(barcode, bitIdx);
        digitalWrite(barcodePin, barcodeDigit);
        barcodeT = loopCount;
      } 
      else if (loopCount - barcodeT >= barcodeTime && bitIdx >= barcodeBits - 1){
        barcodeOn = false;
        closeT = loopCount;
        closecodeOn = true;
        closeCount = 0;
        barcodeDigit = 0;
        digitalWrite(barcodePin, barcodeDigit);
      }
    } 
    else if (closecodeOn){
      if (loopCount - closeT >= barcodecloseTime && closeCount < 2){
        barcodeDigit = !barcodeDigit;
        digitalWrite(barcodePin, barcodeDigit);
        closeCount++;
        closeT = loopCount;
      } 
      else if (loopCount - closeT >= barcodecloseTime && closeCount >= 2){
        digitalWrite(barcodePin, LOW);
        closecodeOn = false;
        initcodeStart = true;
        barcodeEndT = loopCount;
      }
    }
  }
}


void open_valve1() {
  digitalWrite(valveChan1, HIGH);
  valveChan1State = true;
}
void open_valve2() {
  digitalWrite(valveChan2, HIGH);
  valveChan2State = true;
}
void close_valve1() {
  digitalWrite(valveChan1, LOW);
  valveChan1State = false;
}
void close_valve2() {
  digitalWrite(valveChan2, LOW);
  valveChan2State = false;
}

uint16_t linspace(float const n, float const d1, float const d2, uint const i) {
  float v;
  if (n <= 1.0f) {
    v = roundf(d2);
  } else {
    float frac = (float)i / (n - 1.0f);
    if (frac < 0.0f) frac = 0.0f;
    if (frac > 1.0f) frac = 1.0f;
    v = roundf(d1 + frac * (d2 - d1));
  }
  if (v < 0.0f) v = 0.0f;
  if (v > 4095.0f) v = 4095.0f;
  return (uint16_t)v;
}

// Updates all 4 analog channels 
void inline write_4channel_sync(uint16_t ch1, uint16_t ch2, uint16_t ch3, uint16_t ch4) {
  // Bit 15: A/B (0=Ch A, 1=Ch B)
  // Bit 14: BUF (1=Buffered VREF, 0=Unbuffered VREF)
  // Bit 13: GA  (1=1x Gain, 0=2x Gain)
  // Bit 12: SHDN (1=Active output)
  if (ch1 > 4095) ch1 = 4095;
  if (ch2 > 4095) ch2 = 4095;
  if (ch3 > 4095) ch3 = 4095;
  if (ch4 > 4095) ch4 = 4095;

  uint16_t p1 = (0 << 15) | (1 << 14) | (0 << 13) | (1 << 12) | (ch1 & 0x0FFF); // Chip 1, Ch A
  uint16_t p2 = (1 << 15) | (1 << 14) | (0 << 13) | (1 << 12) | (ch2 & 0x0FFF); // Chip 1, Ch B
  uint16_t p3 = (0 << 15) | (1 << 14) | (0 << 13) | (1 << 12) | (ch3 & 0x0FFF); // Chip 2, Ch A
  uint16_t p4 = (1 << 15) | (1 << 14) | (0 << 13) | (1 << 12) | (ch4 & 0x0FFF); // Chip 2, Ch B


    SPI.beginTransaction(SPISettings(20000000, MSBFIRST, SPI_MODE0));

    // ---- LOAD CHIP 1 WAITING REGISTERS ----
    digitalWriteFast(DAC1_CS, LOW);
    SPI.transfer16(p1);
    digitalWriteFast(DAC1_CS, HIGH);

    digitalWriteFast(DAC1_CS, LOW);
    SPI.transfer16(p2);
    digitalWriteFast(DAC1_CS, HIGH);

    // ---- LOAD CHIP 2 WAITING REGISTERS ----
    digitalWriteFast(DAC2_CS, LOW);
    SPI.transfer16(p3);
    digitalWriteFast(DAC2_CS, HIGH);

    digitalWriteFast(DAC2_CS, LOW);
    SPI.transfer16(p4);
    digitalWriteFast(DAC2_CS, HIGH);

    SPI.endTransaction();

    // ---- INSTANTANEOUS SIMULTANEOUS TRIGGER ----
    // Drop the shared LDAC pin to flush all 4 changes to the pins at once
    digitalWriteFast(LDAC_PIN, LOW);
    delayNanoseconds(100);             // Hold pulse briefly (per datasheet spec)
    digitalWriteFast(LDAC_PIN, HIGH);
}

void loop() {
  // 1. ASYNC BINARY TELEMETRY: Write raw packed frames to USB serial
  if (reportData) {
    while (!telemetryQueue.isEmpty()) {
      BinaryTelemetryFrame outbound = telemetryQueue.shift();
      Serial.write(reinterpret_cast<const uint8_t *>(&outbound), sizeof(outbound));
    }
  }

  // 2. ASYNC INBOUND: Listen for <W,...>, <S,...>, <P,...> commands
  recvSerial();

  // 3. ASYNC DECODING: Parse packets safely without locking DACs
  if (newData) {
    parseData();
  }

  if (requestDacZero) {
    requestDacZero = false;
    write_4channel_sync(0, 0, 0, 0);
  }
}
