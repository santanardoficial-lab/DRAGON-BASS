#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include "BinaryData.h"

#define PARAMS(X) X(tune,-24,24,0) X(cut,20,20000,500) X(res,0,100,25) X(env,0,100,45) X(dec,0,100,35) X(acc,0,100,50) \
 X(wave,0,4,2) X(oct,-2,0,-1) X(subw,0,2,2) X(subv,0,100,45) X(vol,0,100,75) X(noise,0,100,0) X(vrate,0.1,20,5) X(vamt,0,100,0) \
 X(drive,0,100,25) X(dist,0,5,2) X(dmix,0,100,40) X(shift,-24,24,0) X(mode_,0,2,1) X(glide,0,100,10) \
 X(aatt,0,100,0) X(adec,0,100,30) X(asus,0,100,80) X(arel,0,100,10) X(fatt,0,100,0) X(fsus,0,100,10) X(frel,0,100,15) \
 X(arp,0,5,0) X(seq,0,1,0) X(hold,0,1,0) X(bpm,40,220,120) X(gate,5,100,60) X(swing,0,100,0) X(range,0,2,0) X(steps,0,65535,65535)
#define E(n,a,b,c) n,
enum { PARAMS(E) NP };
struct Def { const char* id; float lo, hi, def; };
#define D(n,a,b,c) {#n,(float)(a),(float)(b),(float)(c)},
static const Def DEF[NP] = { PARAMS(D) };
enum { DLY, REV, CHO, EQ, SAT, DIS, FLA, PHA, WID, RNG, CMP, NFX };

struct Preset { const char* name; int wave, subv, cut, res, env, dec, drive, dist, oct, arp, seq; };
static const Preset PR[32] = {
 {"Bass Classic",2,45,500,25,45,35,25,2,-1,0,0},{"Sub Bass",0,80,200,0,5,40,0,3,-1,0,0},{"Deep",1,70,250,10,20,50,10,2,-1,0,0},
 {"Monster",3,60,350,55,65,45,75,4,-1,0,0},{"Analog",2,40,700,30,50,40,30,5,-1,0,0},{"Acid",2,0,350,80,75,25,35,1,-1,0,0},
 {"Acid Fire",3,10,450,88,85,22,70,0,-1,0,0},{"Dirty Bass",2,40,900,35,40,35,80,0,-1,0,0},{"Clean Bass",1,50,900,10,25,40,0,3,-1,0,0},
 {"Synth Bass",3,35,800,35,55,30,20,3,-1,0,0},{"House Bass",4,40,600,30,55,20,20,2,-1,0,0},{"Techno Bass",2,50,300,50,60,18,55,1,-1,0,1},
 {"Trap Bass",0,85,400,0,10,90,35,3,-1,0,0},{"Reggaeton Bass",0,70,350,5,30,55,30,2,-1,0,0},{"Hip Hop Bass",1,75,300,10,20,60,20,2,-1,0,0},
 {"Funk Bass",4,25,900,55,70,18,20,5,-1,0,0},{"Vintage Bass",2,35,550,20,40,40,35,0,-1,0,0},{"Retro Bass",3,30,750,30,45,35,25,5,-1,0,0},
 {"Future Bass",2,45,2500,30,35,50,30,3,-1,0,0},{"Dark Bass",3,65,180,35,30,55,30,2,-2,0,0},{"Epic Bass",2,70,900,25,45,70,40,2,-1,0,0},
 {"Cinematic Bass",2,80,300,30,40,90,35,5,-2,0,0},{"Tube Bass",2,40,700,20,40,40,60,2,-1,0,0},{"Germanium",3,35,650,30,45,35,65,0,-1,0,0},
 {"Distortion",2,30,1500,25,40,35,95,4,-1,0,0},{"Sub Attack",0,90,500,10,70,12,30,3,-2,0,0},{"Growl",4,50,400,75,60,45,70,1,-1,0,0},
 {"Robot Bass",4,20,1200,70,50,15,50,4,-1,0,0},{"Sequence",2,40,450,60,65,25,40,1,-1,0,1},{"Arpeggio",3,35,700,45,60,22,25,2,-1,3,0},
 {"Fire",2,50,600,65,70,30,75,1,-1,0,0},{"Ultimate",2,60,650,45,55,38,45,2,-1,0,0}};

static juce::AudioProcessorValueTreeState::ParameterLayout layout() {
    juce::AudioProcessorValueTreeState::ParameterLayout l;
    for (auto& d : DEF) {
        const bool cont = juce::String (d.id) == "cut" || juce::String (d.id) == "vrate";
        juce::NormalisableRange<float> r (d.lo, d.hi, cont ? 0.0f : 1.0f);
        if (cont) r.setSkewForCentre (juce::String (d.id) == "cut" ? 640.0f : 5.0f);
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID {d.id, 1}, d.id, r, d.def));
    }
    for (int i = 0; i < NFX; ++i) {
        const juce::String n (i);
        l.add (std::make_unique<juce::AudioParameterBool> (juce::ParameterID {"on" + n, 1}, "fx on " + n, false));
        l.add (std::make_unique<juce::AudioParameterFloat> (juce::ParameterID {"fx" + n, 1}, "fx amount " + n, 0.0f, 1.0f, 0.4f));
    }
    return l;
}

struct Voice {
    double ph = 0, sph = 0; float note = 36, target = 36, vel = 0.8f, fe = 0; int id = -1, tick = 0; unsigned age = 0;
    juce::ADSR amp, flt; juce::dsp::StateVariableTPTFilter<float> vcf;
};

struct Processor : juce::AudioProcessor {
    juce::AudioProcessorValueTreeState state {*this, nullptr, "DBS", layout()};
    std::atomic<float>* p[NP]; std::atomic<float>* fxOn[NFX]; std::atomic<float>* fxAmt[NFX];
    juce::MidiKeyboardState keyboard; std::atomic<float> level {0};
    Voice voice[16]; juce::Random rnd; int program = 0; unsigned counter = 0;
    double sr = 44100, lfo = 0, ring = 0, clock = 0, gateLeft = 0;
    float bend = 0, wheel = 0; bool pedal = false, down[128] {}, held[128] {};
    int step = 0, arpPos = 0, played[16] {}, numPlayed = 0;
    juce::Reverb reverb; juce::dsp::Chorus<float> chorus, flanger; juce::dsp::Phaser<float> phaser; juce::dsp::Compressor<float> comp;
    juce::IIRFilter shelf[2]; std::vector<float> delay[2]; int dpos = 0;
    std::array<float, 4096> haas {}; int hpos = 0;

    Processor() : AudioProcessor (BusesProperties().withOutput ("Out", juce::AudioChannelSet::stereo(), true)) {
        for (int i = 0; i < NP; ++i) p[i] = state.getRawParameterValue (DEF[i].id);
        for (int i = 0; i < NFX; ++i) { fxOn[i] = state.getRawParameterValue ("on" + juce::String (i)); fxAmt[i] = state.getRawParameterValue ("fx" + juce::String (i)); }
    }
    float v (int i) const { return p[i]->load(); }
    void set (int i, float x) { auto* q = state.getParameter (DEF[i].id); q->setValueNotifyingHost (q->convertTo0to1 (x)); }
    bool isBusesLayoutSupported (const BusesLayout& b) const override { return b.getMainOutputChannelSet() == juce::AudioChannelSet::stereo(); }

    void prepareToPlay (double rate, int block) override {
        sr = rate; keyboard.reset();
        juce::dsp::ProcessSpec mono {sr, 1, 1}, st {sr, (juce::uint32) juce::jmax (block, 8192), 2};
        for (auto& x : voice) { x.amp.setSampleRate (sr); x.flt.setSampleRate (sr); x.amp.reset(); x.vcf.prepare (mono); x.id = -1; }
        chorus.prepare (st); flanger.prepare (st); phaser.prepare (st); comp.prepare (st); reverb.setSampleRate (sr); reverb.reset();
        for (auto& f : shelf) { f.reset(); f.setCoefficients (juce::IIRCoefficients::makeHighShelf (sr, 2000, 0.7, 2.5f)); }
        for (auto& d : delay) d.assign ((size_t) sr, 0.f);
        dpos = 0; clock = gateLeft = 0; numPlayed = 0;
    }
    void releaseResources() override {}

    void on (int n, float vel) {
        const int mode = (int) v(mode_);
        Voice* x = &voice[0];
        if (mode == 0) {
            for (auto& c : voice) {
                if (! c.amp.isActive()) { x = &c; break; }
                if (c.age < x->age) x = &c;
            }
        }
        const bool legato = mode > 0 && x->id >= 0;
        x->target = (float) n; x->id = n; x->vel = vel; x->age = ++counter;
        if (mode == 0 || v(glide) < 1 || ! x->amp.isActive()) x->note = (float) n;
        if (legato && mode == 2) return;
        const auto t = [] (float a) { return 0.002f + a * a * 0.0003f; };
        x->amp.setParameters ({t (v(aatt)), t (v(adec)), v(asus) * 0.01f, t (v(arel))});
        x->flt.setParameters ({t (v(fatt)), t (v(dec)), v(fsus) * 0.01f, t (v(frel))});
        x->amp.noteOn(); x->flt.noteOn();
    }
    void off (int n) {
        if ((int) v(mode_) > 0 && voice[0].id == n)      // mono: fall back to another held key
            for (int i = 127; i >= 0; --i) if (held[i] && i != n) { voice[0].id = voice[0].target = i; if (v(glide) < 1) voice[0].note = (float) i; return; }
        for (auto& x : voice) if (x.id == n) { x.amp.noteOff(); x.flt.noteOff(); x.id = -1; }
    }
    bool clocked() const { return v(arp) > 0 || v(seq) > 0.5f; }
    void releaseStep() { for (int i = 0; i < numPlayed; ++i) off (played[i]); numPlayed = 0; }

    void midiEvent (const juce::MidiMessage& m) {
        const int n = m.getNoteNumber();
        const bool hold = v(::hold) > 0.5f;
        if (m.isNoteOn()) {
            if (hold && std::none_of (down, down + 128, [] (bool b) { return b; }))
                for (int i = 0; i < 128; ++i) if (held[i]) { held[i] = false; if (! clocked()) off (i); }
            down[n] = held[n] = true;
            if (! clocked()) on (n, m.getFloatVelocity());
        } else if (m.isNoteOff()) {
            down[n] = false;
            if (! hold && ! pedal) { held[n] = false; if (! clocked()) off (n); }
        } else if (m.isPitchWheel()) bend = (m.getPitchWheelValue() - 8192) / 4096.0f;
        else if (m.isControllerOfType (1)) wheel = m.getControllerValue() / 127.0f;
        else if (m.isControllerOfType (64)) {
            pedal = m.getControllerValue() > 63;
            if (! pedal && ! hold) for (int i = 0; i < 128; ++i) if (held[i] && ! down[i]) { held[i] = false; if (! clocked()) off (i); }
        } else if (m.isAllNotesOff() || m.isAllSoundOff()) { std::fill (down, down + 128, false); std::fill (held, held + 128, false); for (int i = 0; i < 128; ++i) off (i); }
    }

    void tickStep() {
        releaseStep();
        const int s = step; step = (step + 1) % 16;
        if (v(seq) > 0.5f && ! (((int) v(steps) >> s) & 1)) return;
        int notes[384], count = 0;
        for (int o = 0; o <= (int) v(range); ++o)
            for (int i = 0; i < 128; ++i) if (held[i] && i + o * 12 < 128) notes[count++] = i + o * 12;
        if (count == 0) return;
        const int type = (int) v(arp);
        const float vel = (s % 4 == 0) ? 1.0f : 0.6f;
        if (type == 5) { for (int i = 0; i < juce::jmin (16, count); ++i) { on (notes[i], vel); played[numPlayed++] = notes[i]; } return; }
        int idx = 0;
        const int cycle = juce::jmax (1, 2 * count - 2), k = arpPos++ % (type == 3 ? cycle : count);
        if (type == 1) idx = k; else if (type == 2) idx = count - 1 - k; else if (type == 3) idx = k < count ? k : cycle - k; else if (type == 4) idx = rnd.nextInt (count);
        on (notes[idx], vel); played[numPlayed++] = notes[idx];
    }

    static float blep (double t, double dt) {
        if (t < dt)     { t /= dt;          return (float) (t + t - t * t - 1); }
        if (t > 1 - dt) { t = (t - 1) / dt; return (float) (t * t + t + t + 1); }
        return 0;
    }
    static float osc (int type, double t, double dt) {
        const double pw = type == 4 ? 0.25 : 0.5;
        if (type == 0) return (float) std::sin (t * juce::MathConstants<double>::twoPi);
        if (type == 1) return (float) (1 - 4 * std::abs (t - 0.5));
        if (type == 2) return (float) (2 * t - 1) - blep (t, dt);
        return (t < pw ? 1.f : -1.f) + blep (t, dt) - blep (std::fmod (t + 1 - pw, 1.0), dt);
    }

    float render() {
        lfo += v(vrate) / sr; lfo -= std::floor (lfo);
        const float vib = (float) std::sin (lfo * juce::MathConstants<double>::twoPi) * juce::jmin (1.f, v(vamt) * 0.01f + wheel) * 0.6f;
        const float gl = v(glide) < 1 ? 1.f : 1.f - std::exp ((float) (-1.0 / (sr * v(glide) * 0.003)));
        float sum = 0;
        for (auto& x : voice) {
            if (! x.amp.isActive()) continue;
            x.note += (x.target - x.note) * gl;
            const float semis = x.note + v(tune) + v(shift) + bend + vib;
            const double dt = juce::jmin (0.45, 440.0 * std::pow (2.0, (semis - 69) / 12.0) / sr);
            const double sdt = dt * std::pow (2.0, (double) v(oct));
            x.ph += dt; x.ph -= std::floor (x.ph); x.sph += sdt; x.sph -= std::floor (x.sph);
            const int sw = (int) v(subw);
            float s = osc ((int) v(wave), x.ph, dt) * 0.7f + osc (sw == 2 ? 3 : sw, x.sph, sdt) * v(subv) * 0.01f
                    + (rnd.nextFloat() * 2 - 1) * v(noise) * 0.005f;
            const float fe = x.flt.getNextSample(), acc = 1 - v(::acc) * 0.01f * (1 - x.vel);
            if ((x.tick++ & 15) == 0) {
                const float c = v(cut) * std::pow (2.0f, fe * v(env) * 0.07f * acc);
                x.vcf.setCutoffFrequency (juce::jlimit (20.0f, (float) (sr * 0.45), c));
                x.vcf.setResonance (0.707f + v(res) * 0.09f);
            }
            sum += x.vcf.processSample (0, s) * x.amp.getNextSample() * acc;
        }
        sum *= v(vol) * 0.0035f;
        const float g = 1 + v(drive) * 0.2f, in = sum * g * 2;
        float w = std::tanh (in);
        switch ((int) v(dist)) {
            case 0: w = in >= 0 ? 1 - std::exp (-in) : -0.6f * (1 - std::exp (in * 1.6f)); break;  // germanium
            case 1: w = juce::jlimit (-0.7f, 0.7f, in - in * in * in * 0.15f); break;              // silicon
            case 2: w = std::tanh (in + 0.3f) - std::tanh (0.3f); break;                           // tube
            case 4: w = juce::jlimit (-0.5f, 0.5f, in); break;                                     // hard
            case 5: w = in / (1 + std::abs (in)); break;                                           // analog
            default: break;                                                                        // soft
        }
        return sum + v(dmix) * 0.01f * (w * 0.5f - sum);
    }

    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer& midi) override {
        juce::ScopedNoDenormals nd;
        const int len = buf.getNumSamples();
        buf.clear();
        if (len == 0) return;
        keyboard.processNextMidiBuffer (midi, 0, len, true);
        double bpm = v(::bpm);
        if (auto* ph = getPlayHead())
            if (auto pos = ph->getPosition()) if (pos->getIsPlaying()) if (auto t = pos->getBpm()) bpm = *t;
        if (! clocked() && numPlayed > 0) releaseStep();
        auto it = midi.cbegin();
        auto* L = buf.getWritePointer (0); auto* R = buf.getWritePointer (1);
        for (int i = 0; i < len; ++i) {
            while (it != midi.cend() && (*it).samplePosition <= i) { midiEvent ((*it).getMessage()); ++it; }
            if (clocked()) {
                if (numPlayed > 0 && --gateLeft <= 0) releaseStep();
                const bool any = std::any_of (held, held + 128, [] (bool b) { return b; });
                if (! any) { clock = 0; step = 0; arpPos = 0; releaseStep(); }
                else if (--clock <= 0) {
                    const double len16 = sr * 15.0 / bpm, sw = v(swing) * 0.0033;
                    const double dur = len16 * (step % 2 == 0 ? 1 + sw : 1 - sw);
                    tickStep(); clock = dur; gateLeft = dur * v(gate) * 0.01;
                }
            }
            L[i] = R[i] = render();
        }
        effects (buf);
        level = buf.getMagnitude (0, len);
    }

    bool has (int i) const { return fxOn[i]->load() > 0.5f; }
    float amt (int i) const { return fxAmt[i]->load(); }
    void effects (juce::AudioBuffer<float>& buf) {
        const int len = buf.getNumSamples(), size = (int) delay[0].size();
        for (int i = 0; i < len; ++i) {
            ring += 90.0 / sr; ring -= std::floor (ring);
            const float mod = (float) std::sin (ring * juce::MathConstants<double>::twoPi);
            const int time = (int) ((0.05 + amt (DLY) * 0.7) * sr);
            for (int c = 0; c < 2; ++c) {
                float x = buf.getSample (c, i);
                if (has (SAT)) { const float g = 1 + amt (SAT) * 6; x = std::tanh (x * g) / std::sqrt (g); }
                if (has (DIS)) x = juce::jlimit (-0.3f, 0.3f, x * (1 + amt (DIS) * 20)) * 0.8f;
                if (has (RNG)) x *= 1 + amt (RNG) * (mod - 1);
                if (has (EQ)) x += amt (EQ) * (shelf[c].processSingleSampleRaw (x) - x);
                const float echo = delay[c][(size_t) ((dpos - time + size) % size)];
                delay[c][(size_t) dpos] = (has (DLY) ? x : 0.f) + echo * 0.35f;
                buf.setSample (c, i, has (DLY) ? x + echo * 0.5f : x);
            }
            dpos = (dpos + 1) % size;
        }
        juce::dsp::AudioBlock<float> block (buf); juce::dsp::ProcessContextReplacing<float> ctx (block);
        if (has (CHO)) { chorus.setRate (0.8f); chorus.setDepth (amt (CHO)); chorus.setCentreDelay (12); chorus.setMix (0.4f); chorus.process (ctx); }
        if (has (FLA)) { flanger.setRate (0.3f); flanger.setDepth (amt (FLA)); flanger.setCentreDelay (3); flanger.setFeedback (0.6f); flanger.setMix (0.5f); flanger.process (ctx); }
        if (has (PHA)) { phaser.setRate (0.5f); phaser.setDepth (amt (PHA)); phaser.setCentreFrequency (700); phaser.setFeedback (0.5f); phaser.setMix (0.5f); phaser.process (ctx); }
        if (has (CMP)) { comp.setThreshold (-6 - 30 * amt (CMP)); comp.setRatio (4); comp.setAttack (8); comp.setRelease (120); comp.process (ctx); }
        if (has (REV)) { juce::Reverb::Parameters r; r.wetLevel = amt (REV) * 0.4f; r.dryLevel = 0.85f; r.roomSize = 0.6f; reverb.setParameters (r);
            reverb.processStereo (buf.getWritePointer (0), buf.getWritePointer (1), len); }
        if (has (WID)) {    // Haas delay on the right channel widens the mono synth
            auto* r = buf.getWritePointer (1);
            const int back = 1 + (int) (amt (WID) * 0.012 * sr);
            for (int i = 0; i < len; ++i) {
                haas[(size_t) hpos] = r[i];
                r[i] = haas[(size_t) ((hpos - back + 4096) % 4096)];
                hpos = (hpos + 1) % 4096;
            }
        }
    }

    int getNumPrograms() override { return 32; }
    int getCurrentProgram() override { return program; }
    const juce::String getProgramName (int i) override { return juce::String (i + 1).paddedLeft ('0', 2) + ". Dragon " + PR[i].name; }
    void changeProgramName (int, const juce::String&) override {}
    void setCurrentProgram (int i) override {
        program = (i + 32) % 32; const auto& q = PR[program];
        const int ids[] = {wave, subv, cut, res, env, dec, drive, dist, oct, arp, seq};
        const int vals[] = {q.wave, q.subv, q.cut, q.res, q.env, q.dec, q.drive, q.dist, q.oct, q.arp, q.seq};
        for (int k = 0; k < 11; ++k) set (ids[k], (float) vals[k]);
    }
    std::unique_ptr<juce::XmlElement> xml() { auto t = state.copyState(); t.setProperty ("program", program, nullptr); return t.createXml(); }
    void load (const juce::XmlElement& x) {
        if (! x.hasTagName (state.state.getType())) return;
        auto t = juce::ValueTree::fromXml (x); program = juce::jlimit (0, 31, (int) t.getProperty ("program", 0)); state.replaceState (t);
    }
    void getStateInformation (juce::MemoryBlock& mb) override { if (auto x = xml()) copyXmlToBinary (*x, mb); }
    void setStateInformation (const void* d, int s) override { if (auto x = getXmlFromBinary (d, s)) load (*x); }
    const juce::String getName() const override { return "DragonBass"; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 3.0; }
    bool hasEditor() const override { return true; }
    juce::AudioProcessorEditor* createEditor() override;
};

using APVTS = juce::AudioProcessorValueTreeState;
struct Look : juce::LookAndFeel_V4 {
    void drawRotarySlider (juce::Graphics& g, int x, int y, int w, int h, float t, float a0, float a1, juce::Slider&) override {
        auto r = juce::Rectangle<int> (x, y, w, h).toFloat().reduced (4);
        const auto c = r.getCentre(); const float a = a0 + t * (a1 - a0), rad = r.getWidth() / 2;
        g.setGradientFill ({juce::Colours::white, r.getX(), r.getY(), juce::Colour (0xff5d626e), r.getRight(), r.getBottom(), false});
        g.fillEllipse (r.reduced (4));
        juce::Path arc; arc.addCentredArc (c.x, c.y, rad, rad, 0, a0, a, true);
        g.setColour (juce::Colour (0xff1e90ff)); g.strokePath (arc, juce::PathStrokeType (4));
        g.setColour (juce::Colours::black); g.drawLine ({c, c.getPointOnCircumference (rad - 5, a)}, 3);
    }
};

struct Content : juce::Component, juce::Timer {
    Processor& proc; Look look; juce::MidiKeyboardComponent keys;
    juce::Image bg = juce::ImageCache::getFromMemory (BinaryData::bg_png, BinaryData::bg_pngSize);
    juce::OwnedArray<juce::Slider> sliders; juce::OwnedArray<APVTS::SliderAttachment> sa;
    juce::OwnedArray<juce::ToggleButton> toggles; juce::OwnedArray<APVTS::ButtonAttachment> ba;
    juce::OwnedArray<juce::ComboBox> combos; juce::OwnedArray<APVTS::ComboBoxAttachment> ca;
  juce::ToggleButton step[16]; juce::ComboBox presets; juce::TextButton btn[3];
    std::unique_ptr<juce::FileChooser> chooser; std::vector<std::pair<juce::String, juce::Rectangle<int>>> labels;

    void knob (const juce::String& id, int cx, int cy, int size) {
        auto* s = sliders.add (new juce::Slider (juce::Slider::RotaryHorizontalVerticalDrag, juce::Slider::NoTextBox));
        s->setPopupDisplayEnabled (true, false, this); s->setLookAndFeel (&look);
        s->setBounds (juce::Rectangle<int> (size, size).withCentre ({cx, cy})); addAndMakeVisible (s);
        sa.add (new APVTS::SliderAttachment (proc.state, id, *s));
    }
    void combo (int param, juce::Rectangle<int> r, const juce::StringArray& items) {
        auto* c = combos.add (new juce::ComboBox()); c->addItemList (items, 1); c->setBounds (r); addAndMakeVisible (c);
        // parameter values start at lo, combo indices at 0
        ca.add (new APVTS::ComboBoxAttachment (proc.state, DEF[param].id, *c));
    }
    Content (Processor& pr) : proc (pr), keys (pr.keyboard, juce::MidiKeyboardComponent::horizontalKeyboard) {
        const int top[6] = {523, 668, 812, 961, 1113, 1264};
        const char* topId[6] = {"tune","cut","res","env","dec","acc"};
        for (int i = 0; i < 6; ++i) knob (topId[i], top[i], 88, 68);for (int i = 0; i < 3; ++i) btn[i].setButtonText (juce::StringArray {"SAVE", "LOAD", "RESET"}[i]);
        knob ("oct", 122, 486, 92); knob ("subv", 331, 486, 84); knob ("vol", 553, 486, 92); knob ("vrate", 763, 488, 80);
        knob ("vamt", 929, 488, 80); knob ("drive", 1138, 488, 80); knob ("dmix", 1548, 484, 84); knob ("shift", 425, 252, 120);
        combo (dist, {1224,440,172,28}, {"Germanio","Silicio","Tube","Soft Clip","Hard Clip","Analogico"});
        combo (wave, {92,62,200,32}, {"Seno","Triangulo","Sierra","Cuadrada","Pulso"});
        combo (subw, {385,455,62,30}, {"Sen","Tri","Cua"});
        combo (mode_, {1300,610,135,30}, {"Poli","Mono","Legato"});
        combo (arp, {1300,680,135,30}, {"Arp OFF","UP","DOWN","UP/DOWN","RANDOM","CHORD"});
        const int fxx[NFX] = {95,208,325,440,557,671,785,901,1021,1132,1248};
        for (int i = 0; i < NFX; ++i) {
            auto* t = toggles.add (new juce::ToggleButton ("ON")); t->setBounds (fxx[i] - 30, 782, 64, 30); addAndMakeVisible (t);
            ba.add (new APVTS::ButtonAttachment (proc.state, "on" + juce::String (i), *t));
            knob ("fx" + juce::String (i), fxx[i], 842, 54);
        }
        const std::pair<int, const char*> sw[2] = {{::hold, "HOLD"}, {seq, "SECUENCIA"}};
        for (int i = 0; i < 2; ++i) {
            auto* t = toggles.add (new juce::ToggleButton (sw[i].second)); t->setBounds (1490, 610 + i * 55, 140, 40); addAndMakeVisible (t);
            ba.add (new APVTS::ButtonAttachment (proc.state, DEF[sw[i].first].id, *t));
        }
        const char* extra[13] = {"aatt","adec","asus","arel","fatt","fsus","frel","noise","glide","bpm","gate","swing","range"};
        const char* names[13] = {"Amp A","Amp D","Amp S","Amp R","Filtro A","Filtro S","Filtro R","Ruido","Glide","BPM","Duracion","Swing","Octavas"};
        for (int i = 0; i < 13; ++i) { knob (extra[i], 80 + i * 122, 1060, 66); labels.push_back ({names[i], {30 + i * 122, 1095, 100, 20}}); }
        for (int i = 0; i < 16; ++i) {
            step[i].setButtonText (juce::String (i + 1)); step[i].setBounds (380 + i * 80, 960, 70, 36); addAndMakeVisible (step[i]);
            step[i].onClick = [this, i] { const int m = (int) proc.v (steps), bit = 1 << i; proc.set (steps, (float) (step[i].getToggleState() ? m | bit : m & ~bit)); };
        }
        for (int i = 0; i < 32; ++i) presets.addItem (proc.getProgramName (i), i + 1);
        presets.setBounds (30, 962, 300, 32); addAndMakeVisible (presets);
        presets.onChange = [this] { if (presets.getSelectedId() - 1 != proc.program) proc.setCurrentProgram (presets.getSelectedId() - 1); };
        for (int i = 0; i < 3; ++i) { btn[i].setBounds (30 + i * 102, 1000, 96, 26); addAndMakeVisible (btn[i]); btn[i].onClick = [this, i] { press (i); }; }
        keys.setBounds (22, 570, 1250, 150); keys.setAvailableRange (12, 108); keys.setLowestVisibleKey (24);
        keys.setKeyWidth (1250.0f / 29); keys.setOctaveForMiddleC (4);
        keys.setColour (juce::MidiKeyboardComponent::keyDownOverlayColourId, juce::Colour (0xff1e90ff));
        addAndMakeVisible (keys);
        setSize (1672, 1121); startTimerHz (30);
    }
    ~Content() override { for (auto* s : sliders) s->setLookAndFeel (nullptr); }
    void press (int i) {
        if (i == 2) { proc.setCurrentProgram (proc.program); return; }
        const bool save = i == 0;
        chooser = std::make_unique<juce::FileChooser> (save ? "Guardar preset" : "Cargar preset",
            juce::File::getSpecialLocation (juce::File::userDocumentsDirectory), "*.dragonbass");
        chooser->launchAsync (juce::FileBrowserComponent::canSelectFiles
            | (save ? juce::FileBrowserComponent::saveMode : juce::FileBrowserComponent::openMode),
            [this, save] (const juce::FileChooser& fc) {
                auto f = fc.getResult(); if (f == juce::File()) return;
                if (save) { if (auto x = proc.xml()) x->writeTo (f.withFileExtension ("dragonbass")); }
                else if (auto x = juce::parseXML (f)) proc.load (*x);
            });
    }
    void timerCallback() override {
        presets.setSelectedId (proc.program + 1, juce::dontSendNotification);
        for (int i = 0; i < 16; ++i) step[i].setToggleState (((int) proc.v (steps) >> i) & 1, juce::dontSendNotification);
        repaint (1330, 740, 342, 160);
    }
    void paint (juce::Graphics& g) override {
        g.fillAll (juce::Colour (0xff10141f));
        g.drawImageAt (bg, 0, 0);
        g.setColour (juce::Colour (0xff10141f));
        g.fillRect (1288, 560, 372, 175); g.fillRect (1368, 752, 280, 135); g.fillRect (1208, 760, 80, 22);
        g.setColour (juce::Colours::white); g.setFont (juce::Font (juce::FontOptions (16.0f, juce::Font::bold)));
        g.drawText ("Modo de voz", 1300, 586, 135, 20, juce::Justification::centred);
        g.drawText ("Arpegiador", 1300, 656, 135, 20, juce::Justification::centred);
        g.drawText ("Compresor", 1208, 760, 80, 22, juce::Justification::centred);
        g.drawText ("Salida", 1368, 758, 280, 22, juce::Justification::centred);
        g.setColour (juce::Colours::limegreen); g.fillRect (1388, 820, (int) (240 * juce::jmin (1.0f, proc.level.load())), 18);
        g.setColour (juce::Colours::white);
        for (auto& l : labels) g.drawText (l.first, l.second, juce::Justification::centred);
        g.drawText ("SHIFT", 365, 312, 120, 22, juce::Justification::centred);
        g.setColour (juce::Colour (0xff0b2a6b)); g.setFont (juce::Font (juce::FontOptions (34.0f, juce::Font::bold)));
        g.drawText ("BY DRAGON", 1405, 22, 247, 126, juce::Justification::centred);
    }
};

struct Editor : juce::AudioProcessorEditor {
    Content content;
    Editor (Processor& p) : AudioProcessorEditor (p), content (p) {
        addAndMakeVisible (content); setResizable (true, true); setResizeLimits (836, 560, 1672, 1121);
        getConstrainer()->setFixedAspectRatio (1672.0 / 1121.0); setSize (1254, 841);
    }
    void resized() override { content.setTransform (juce::AffineTransform::scale (getWidth() / 1672.0f)); }
};
juce::AudioProcessorEditor* Processor::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Processor(); }
