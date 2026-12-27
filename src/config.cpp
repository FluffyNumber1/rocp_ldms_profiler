#include "config.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <regex>
#include <unordered_set>
#include <unordered_map>


/*
Configuration file uses INI format:
    plain-text key-value pairs organized into sections.

Valid sections:
    [tool], [ldms], [pc], [device], [dispatch], [trace]

Single-line comments may begin with '#' or ';'.
*/

namespace rocm_ldms{
    namespace{
        std::string trim(std::string value)
        {
            auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
            value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
            value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
            return value;
        }

        bool parse_bool(const std::string& value)
        {
            std::string lower = value;
            std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char ch) {
                return static_cast<char>(std::tolower(ch));
            });

            if(lower == "true" || lower == "yes" || lower == "on" || lower == "1") return true;
            if(lower == "false" || lower == "no" || lower == "off" || lower == "0") return false;
            throw std::runtime_error{"Invalid boolean value: " + value+"."};
        }

        size_t parse_size(const std::string& value, const std::string& key)
        {
            if(value.empty() || !std::all_of(value.begin(), value.end(), [](unsigned char ch) {
                return std::isdigit(ch);
            })) throw std::runtime_error{"Invalid " + key + ": " + value+"."};
            size_t index = 0;
            const unsigned long long parsed = std::stoull(value, &index, 10);
            if(index != value.size() || parsed == 0 || parsed > std::numeric_limits<size_t>::max())
                throw std::runtime_error{"Invalid " + key + ": " + value+"."};
            return static_cast<size_t>(parsed);
        }

        ToolConfig::Pc::Method parse_pc_method(std::string value)
        {
            std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
                return ch == '-' ? '_' : static_cast<char>(std::tolower(ch));
            });
            if(value == "stochastic") return ToolConfig::Pc::Method::Stochastic;
            if(value == "host_trap") return ToolConfig::Pc::Method::HostTrap;
            throw std::runtime_error{"pc.method must be stochastic or host_trap"};
        }

        std::vector<std::string> parse_list(const std::string& value)
        {
            std::vector<std::string> output;
            std::stringstream input{value};
            std::string item;
            while(std::getline(input, item, ','))
            {
                item = trim(item);
                if(!item.empty()) output.push_back(std::move(item));
            }
            return output;
        }

    }
    ToolConfig load_config(const std::string& path){
        std::ifstream input{path};
    if(!input) throw std::runtime_error{"Could not open config file: " + path+"."};

    ToolConfig config{};
    std::string section;
    std::string line;
    size_t line_number = 0;

    while(std::getline(input, line))
    {
        ++line_number;
        line = trim(line);
        if(line.empty() || line.front() == '#' || line.front() == ';') continue;

        if(line.front() == '[' && line.back() == ']')
        {
            section = trim(line.substr(1, line.size() - 2));
            continue;
        }

        const size_t equals = line.find('=');
        if(equals == std::string::npos){
            throw std::runtime_error{"Invalid config line " + std::to_string(line_number) + "."};
        }
        const std::string key = trim(line.substr(0,equals));
        const std::string value = trim(line.substr(equals+1));
        const std::string full = section + "." + key;

        if(full == "device.agents") config.device.agents = value;
        else if(full == "device.flush_on_window") config.device.flush_on_window = parse_bool(value);
        else if(full == "tool.noop") config.tool.noop = parse_bool(value);
        else if(full == "tool.output_mode") {
            if(value == "publish") config.tool.output_mode = ToolConfig::OutputMode::Publish;
            else if(value == "discard") config.tool.output_mode = ToolConfig::OutputMode::Discard;
            else if(value == "encode") config.tool.output_mode = ToolConfig::OutputMode::Encode;
            else throw std::runtime_error{"tool.output_mode must be publish, discard or encode"};
        }
        else if(full == "tool.window_ms") config.tool.window_ms = parse_size(value, full);
        else if(full == "tool.max_records_per_message")
            config.tool.max_records_per_message = parse_size(value, full);
        else if(full == "tool.max_message_bytes")
            config.tool.max_message_bytes = parse_size(value, full);
        else if(full == "ldms.host") config.ldms.host = value;
        else if(full == "ldms.port") config.ldms.port = value;
        else if(full == "ldms.xprt") config.ldms.xprt = value;
        else if(full == "ldms.auth") config.ldms.auth = value;
        // Accept existing fat1 INIs without making the wire type selectable.
        else if(full == "ldms.message_type") {
            if(value != "string")
                throw std::runtime_error{"Only LDMS STRING transport is supported. Remove ldms.message_type or set it to string."};
        }
        else if(full == "pc.enabled") config.pc.enabled = parse_bool(value);
        else if(full == "pc.method") config.pc.method = parse_pc_method(value);
        else if(full == "pc.interval_cycles") config.pc.interval_cycles = parse_size(value, full);
        else if(full == "pc.interval_us") config.pc.interval_us = parse_size(value, full);
        else if(full == "device.enabled") config.device.enabled = parse_bool(value);
        else if(full == "device.interval_ms") config.device.interval_ms = parse_size(value, full);
        else if(full == "device.counters") config.device.counters = parse_list(value);
        else if(full == "device.counter_groups") {
            std::stringstream groups(value); std::string group;
            if(value.empty() || value.back()==';') throw std::runtime_error{"empty device counter group"};
            while(std::getline(groups,group,';')) {
                auto names=parse_list(group);
                if(names.empty() || group.find(",,")!=std::string::npos ||
                   trim(group).front()==',' || trim(group).back()==',')
                    throw std::runtime_error{"empty device counter entry"};
                std::unordered_set<std::string> unique(names.begin(),names.end());
                if(unique.size()!=names.size()) throw std::runtime_error{"duplicate device counter"};
                config.device.counter_groups.push_back(std::move(names));
            }
            if(config.device.counter_groups.size()>63) throw std::runtime_error{"too many device groups"};
        }
        else if(full == "dispatch.enabled") config.dispatch.enabled = parse_bool(value);
        else if(full == "dispatch.method") config.dispatch.method = value;
        else if(full == "dispatch.agents") config.dispatch.agents = value;
        else if(full == "dispatch.kernel_include") config.dispatch.kernel_include = value;
        else if(full == "dispatch.kernel_exclude") config.dispatch.kernel_exclude = value;
        else if(full == "dispatch.first_dispatch") config.dispatch.first_dispatch = parse_size(value, full);
        else if(full == "dispatch.every_n") config.dispatch.every_n = parse_size(value, full);
        else if(full == "dispatch.max_dispatches")
            config.dispatch.max_dispatches = value == "0" ? 0 : parse_size(value, full);
        else if(full == "dispatch.counter_groups") {
            config.dispatch.counter_groups.clear();
            std::stringstream groups{value};
            std::string group;
            if(value.empty() || value.back() == ';')
                throw std::runtime_error{"dispatch.counter_groups contains an empty group"};
            while(std::getline(groups, group, ';')) {
                auto counters = parse_list(group);
                std::stringstream entries{group};
                std::string entry;
                while(std::getline(entries, entry, ','))
                    if(trim(entry).empty())
                        throw std::runtime_error{"dispatch.counter_groups contains an empty counter"};
                std::unordered_set<std::string> unique;
                if(counters.empty() || trim(group).front() == ',' || trim(group).back() == ',' ||
                   group.find(",,") != std::string::npos)
                    throw std::runtime_error{"dispatch.counter_groups contains an empty counter/group"};
                for(const auto& counter : counters)
                    if(!unique.insert(counter).second)
                        throw std::runtime_error{"duplicate counter in dispatch group: " + counter};
                config.dispatch.counter_groups.push_back(std::move(counters));
            }
        }
        else if(full == "trace.enabled") config.trace.enabled = parse_bool(value);
        else if(full == "trace.flush_on_window") config.trace.flush_on_window = parse_bool(value);
        // Legacy fat1 INIs may still specify this retired encoder optimization.
        else if(full == "trace.fast_json") (void)parse_bool(value);
        else if(full == "trace.batched_callbacks") config.trace.batched_callbacks = parse_bool(value);
        else if(full == "trace.hip_runtime") config.trace.hip_runtime = parse_bool(value);
        else if(full == "trace.kernel_dispatch") config.trace.kernel_dispatch = parse_bool(value);
        else if(full == "trace.memory_copy") config.trace.memory_copy = parse_bool(value);
        else if(full == "trace.memory_allocation") config.trace.memory_allocation = parse_bool(value);
        else if(full == "trace.scratch_memory") config.trace.scratch_memory = parse_bool(value);
        else if(full == "trace.runtime_initialization")
            config.trace.runtime_initialization = parse_bool(value);
        else if(full == "trace.correlation_retirement")
            config.trace.correlation_retirement = parse_bool(value);
        else
            throw std::runtime_error{"Unknown config key '" + full + "' on line " +
                                     std::to_string(line_number)+"."};
    }
    if(config.pc.enabled && config.device.enabled) throw std::runtime_error{ "PC.enabled and Device.enabled cannot both be true. PC sampling and device counter collection must be tested as separate modes."};

    if(config.device.enabled && config.device.counters.empty()) throw std::runtime_error{"Device.enabled=true requires at least one device counter."};
    if(config.dispatch.method != "single" && config.dispatch.method != "kernel_replay")
        throw std::runtime_error{"dispatch.method must be single or kernel_replay"};
    if(config.dispatch.enabled) {
        if(config.pc.enabled || config.device.enabled)
            throw std::runtime_error{"dispatch counting requires pc.enabled=false and device.enabled=false"};
        if(config.dispatch.counter_groups.empty())
            throw std::runtime_error{"dispatch.enabled=true requires counter_groups"};
        if(config.dispatch.method == "single" && config.dispatch.counter_groups.size() != 1)
            throw std::runtime_error{"dispatch.method=single requires exactly one counter group"};
        if(config.dispatch.method == "kernel_replay" && config.trace.enabled)
            throw std::runtime_error{"kernel replay currently requires trace.enabled=false to avoid counting replay passes as application events"};
        try {
            std::regex include{config.dispatch.kernel_include};
            std::regex exclude{config.dispatch.kernel_exclude};
        } catch(const std::regex_error&) {
            throw std::runtime_error{"invalid dispatch kernel filter regex"};
        }
    }
    return config;
}
}
